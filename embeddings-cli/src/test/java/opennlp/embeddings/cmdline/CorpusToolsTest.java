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
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.cmdline.BasicCmdLineTool;
import opennlp.tools.cmdline.TerminateToolException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The exit codes and messages of the corpus and evaluation tools: an argument error or
 * malformed input data ends with code 1, a file that cannot be read with code -1, and an
 * argument error is reported before any input file is read.
 */
class CorpusToolsTest {

  @TempDir
  Path directory;

  /**
   * Runs a tool and returns the exception it terminates with.
   *
   * @param tool The tool.
   * @param args The tool arguments.
   * @return The termination.
   */
  private static TerminateToolException terminate(BasicCmdLineTool tool, String... args) {
    return assertThrows(TerminateToolException.class, () -> tool.run(args));
  }

  /**
   * An out-of-range bit width or depth is an argument error even when the model directory does
   * not exist: the tool checks its numbers before it loads the model or reads the corpus.
   */
  @ParameterizedTest
  @CsvSource({
      "-bits,1,-bits must be between 2 and 4: 1",
      "-bits,5,-bits must be between 2 and 4: 5",
      "-topK,0,-topK must be at least 1: 0",
      "-topK,-3,-topK must be at least 1: -3"})
  void testEvalVectorSearchChecksNumbersBeforeReadingFiles(String option, String value,
                                                           String message) {
    final TerminateToolException error = terminate(new EvalVectorSearchTool(),
        "-model", directory.resolve("missing-model").toString(),
        "-passages", directory.resolve("missing.jsonl").toString(),
        "-dictionary", directory.resolve("missing.tsv").toString(),
        "-out", directory.resolve("report.md").toString(),
        option, value);

    assertEquals(1, error.getCode());
    assertEquals(message, error.getMessage());
  }

  /** The vocabulary limits are checked before the dictionary and passages are read. */
  @ParameterizedTest
  @CsvSource({
      "-minFrequency,0,minFrequency must be at least one: 0",
      "-maxTerms,0,maxTerms must be at least one: 0"})
  void testLearnVocabularyChecksNumbersBeforeReadingFiles(String option, String value,
                                                          String message) {
    final TerminateToolException error = terminate(new LearnVocabularyTool(),
        "-dictionary", directory.resolve("missing.tsv").toString(),
        "-passages", directory.resolve("missing.jsonl").toString(),
        "-out", directory.resolve("vocabulary.tsv").toString(),
        option, value);

    assertEquals(1, error.getCode());
    assertEquals(message, error.getMessage());
  }

  /** A raw directory without a single page is a user error, as for the reporter tool. */
  @Test
  void testNormalizeDictionaryRejectsADirectoryWithoutPages() {
    final TerminateToolException error = terminate(new NormalizeDictionaryTool(),
        "-rawDir", directory.toString(), "-out", directory.resolve("dictionary.tsv").toString());

    assertEquals(1, error.getCode());
    assertEquals("No .htm files in " + directory, error.getMessage());
  }

  /** A raw directory without a volume zip is a user error. */
  @Test
  void testNormalizeReporterRejectsADirectoryWithoutZips() throws IOException {
    Files.createDirectory(directory.resolve("volume.zip"));

    final TerminateToolException error = terminate(new NormalizeReporterTool(),
        "-rawDir", directory.toString(), "-out", directory.resolve("passages.jsonl").toString());

    assertEquals(1, error.getCode());
    assertEquals("No .zip files in " + directory, error.getMessage());
  }

  /** A raw directory that does not exist cannot be read, for both normalizers alike. */
  @Test
  void testNormalizersReportAMissingDirectoryAsAnIoError() {
    final String missing = directory.resolve("missing").toString();
    final String out = directory.resolve("out").toString();

    assertEquals(-1, terminate(new NormalizeDictionaryTool(), "-rawDir", missing, "-out", out)
        .getCode());
    assertEquals(-1, terminate(new NormalizeReporterTool(), "-rawDir", missing, "-out", out)
        .getCode());
  }
}
