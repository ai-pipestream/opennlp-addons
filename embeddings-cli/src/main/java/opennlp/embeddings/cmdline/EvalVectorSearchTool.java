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

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

import opennlp.embeddings.QuantizedEmbeddingMatrix;
import opennlp.embeddings.StaticEmbeddingModel;
import opennlp.embeddings.corpus.CasePassage;
import opennlp.embeddings.corpus.DictionaryEntry;
import opennlp.embeddings.eval.SearchEvaluator;
import opennlp.tools.cmdline.ArgumentParser;
import opennlp.tools.cmdline.BasicCmdLineTool;
import opennlp.tools.cmdline.TerminateToolException;
import opennlp.tools.util.InvalidFormatException;

/**
 * Evaluates exact and quantized vector search over a passage corpus and writes markdown and TSV
 * reports. See {@link SearchEvaluator} for the metrics.
 */
public class EvalVectorSearchTool extends BasicCmdLineTool {

  interface Params extends EvalVectorSearchParams {
  }

  /** {@inheritDoc} */
  @Override
  public String getShortDescription() {
    return "Evaluates exact and quantized vector search over an embedded passage corpus";
  }

  /** {@inheritDoc} */
  @Override
  public String getHelp() {
    return "Usage: " + CLI.CMD + " " + getName() + " " + ArgumentParser.createUsage(Params.class);
  }

  /**
   * {@inheritDoc}
   * The bit width and depth are checked before any file is read. Report paths must be distinct
   * from input paths and must not be dangling symbolic links.
   */
  @Override
  public void run(String[] args) {
    final Params params = validateAndParseParams(args, Params.class);
    final int bits = params.getBits();
    if (bits < QuantizedEmbeddingMatrix.MIN_BITS || bits > QuantizedEmbeddingMatrix.MAX_BITS) {
      throw new TerminateToolException(1, "-bits must be between "
          + QuantizedEmbeddingMatrix.MIN_BITS + " and " + QuantizedEmbeddingMatrix.MAX_BITS
          + ": " + bits);
    }
    final int topK = params.getTopK();
    if (topK < 1) {
      throw new TerminateToolException(1, "-topK must be at least 1: " + topK);
    }
    final SearchEvaluator.Report report;
    final EvaluationReportFiles reports;
    try {
      final Path passagesFile = Path.of(params.getPassages());
      final Path dictionaryFile = Path.of(params.getDictionary());
      reports = new EvaluationReportFiles(Path.of(params.getOut()), passagesFile, dictionaryFile);
      final StaticEmbeddingModel model = StaticEmbeddingModel.load(Path.of(params.getModel()));
      final List<CasePassage> passages = CasePassage.readJsonl(passagesFile);
      final List<DictionaryEntry> dictionary = DictionaryEntry.readTsv(dictionaryFile);
      System.out.println("Evaluating " + passages.size() + " passages and "
          + dictionary.size() + " headwords at " + bits + " bits, top " + topK);
      report = SearchEvaluator.run(model, passages, dictionary, bits, params.getSeed(), topK);
      reports.write(report.toMarkdown(), report.toTsv());
    } catch (IllegalArgumentException | InvalidFormatException e) {
      throw new TerminateToolException(1, e.getMessage(), e);
    } catch (IOException e) {
      throw new TerminateToolException(-1,
          "IO error while evaluating: " + e.getMessage(), e);
    }
    System.out.println(String.format(Locale.ROOT,
        "Fidelity recall@%d %.3f, exact QPS %.0f, quantized QPS %.0f", report.topK(),
        report.fidelityRecallAtK(), report.flat().queriesPerSecond(),
        report.quantized().queriesPerSecond()));
    System.out.println("Wrote " + reports);
  }
}
