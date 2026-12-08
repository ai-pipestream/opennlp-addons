/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package opennlp.embeddings.cmdline;

import java.io.File;
import java.io.IOException;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import opennlp.embeddings.ModelDistiller;
import opennlp.tools.cmdline.ArgumentParser;
import opennlp.tools.cmdline.BasicCmdLineTool;
import opennlp.tools.cmdline.CmdLineUtil;
import opennlp.tools.cmdline.TerminateToolException;
import opennlp.tools.embeddings.EmbeddingException;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.ext.ProviderResolutionException;

/**
 * Distills a local or Hugging Face sentence-transformer into a static embedding model. The
 * pipeline applies the teacher model, PCA, and Zipf weighting through {@link ModelDistiller}.
 */
public class DistillModelTool extends BasicCmdLineTool {

  /** The byte order mark that an editor may write at the start of a UTF-8 term file. */
  private static final char BYTE_ORDER_MARK = '\uFEFF';

  /** Command-line parameters accepted by this tool. */
  interface Params extends DistillModelParams {
  }

  /** {@inheritDoc} */
  @Override
  public String getShortDescription() {
    return "Distills a sentence-transformer teacher into a static embedding model";
  }

  /**
   * {@inheritDoc}
   *
   * <p>The usage line names the {@code opennlp-embeddings} launcher that runs this tool.</p>
   */
  @Override
  public String getHelp() {
    return "Usage: " + CLI.CMD + " " + getName() + " " + ArgumentParser.createUsage(Params.class);
  }

  /** {@inheritDoc} */
  @Override
  public void run(String[] args) {
    // -teacher and -out are mandatory parameters, so validateAndParseParams has already
    // rejected the invocation if either is absent.
    final Params params = validateAndParseParams(args, Params.class);
    if (params.getTerms() != null) {
      CmdLineUtil.checkInputFile("term", new File(params.getTerms()));
    }
    final ModelDistiller.ProgressListener listener = System.out::println;
    final ModelDistiller.Result result;
    try {
      final List<String> terms = params.getTerms() == null
          ? List.of() : readTerms(Path.of(params.getTerms()));
      result = new ModelDistiller(params.getPcaDims(), listener)
          .distill(teacherReference(params.getTeacher()), Path.of(params.getOut()), terms);
    } catch (IllegalArgumentException | InvalidFormatException | ProviderResolutionException e) {
      throw new TerminateToolException(1, e.getMessage(), e);
    } catch (EmbeddingException e) {
      throw new TerminateToolException(-1,
          "The teacher failed while distilling: " + e.getMessage(), e);
    } catch (IOException e) {
      throw new TerminateToolException(-1,
          "IO error while distilling: " + e.getMessage(), e);
    }
    System.out.println("Distilled and verified a " + result.family() + " model: "
        + TableSummary.rows(result.vocabularySize(), result.termCount())
        + ", " + result.teacherDimension() + "d -> "
        + result.dimension() + "d, PCA kept "
        + formatPercentage(result.explainedVarianceRatio()) + "% of the variance");
  }

  /**
   * {@return the teacher reference to hand to the distiller} A teacher that names an existing
   * directory is passed as its absolute path, so that a relative path with a parent segment,
   * such as {@code ../teacher}, names the directory the shell would open. Any other teacher is
   * passed unchanged, to be read as a Hugging Face model id.
   *
   * @param teacher The {@code -teacher} argument.
   */
  private String teacherReference(String teacher) {
    final Path local = Path.of(teacher);
    return Files.isDirectory(local) ? local.toAbsolutePath().toString() : teacher;
  }

  /**
   * Formats a variance ratio as a percentage with one decimal place.
   *
   * @param ratio The variance ratio.
   * @return The percentage using a decimal point independently of the default locale.
   */
  private String formatPercentage(double ratio) {
    return BigDecimal.valueOf(ratio).movePointRight(2)
        .setScale(1, RoundingMode.HALF_UP).toPlainString();
  }

  /**
   * Reads a term file: UTF-8 text with one term per line, text after the first tab ignored,
   * Unicode whitespace around a term trimmed, blank lines skipped, and a byte order mark at the
   * start of the file ignored. A learned vocabulary TSV (term, count, source) therefore works
   * unchanged.
   *
   * @param file The term file.
   * @return The terms in file order.
   * @throws InvalidFormatException Thrown if the file is not valid UTF-8.
   * @throws IOException Thrown if reading the file fails.
   */
  List<String> readTerms(Path file) throws IOException {
    final List<String> lines;
    try {
      lines = Files.readAllLines(file, StandardCharsets.UTF_8);
    } catch (CharacterCodingException e) {
      throw new InvalidFormatException(
          "The term file is not valid UTF-8! Path: " + file.toAbsolutePath(), e);
    }
    final List<String> terms = new ArrayList<>(lines.size());
    for (int i = 0; i < lines.size(); i++) {
      String line = lines.get(i);
      if (i == 0 && !line.isEmpty() && line.charAt(0) == BYTE_ORDER_MARK) {
        line = line.substring(1);
      }
      final int tab = line.indexOf('\t');
      final String term = StringUtil.trimUnicodeWhitespace(tab < 0 ? line : line.substring(0, tab));
      if (!term.isEmpty()) {
        terms.add(term);
      }
    }
    return terms;
  }
}
