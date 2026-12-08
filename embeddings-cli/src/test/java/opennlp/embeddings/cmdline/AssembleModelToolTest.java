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
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.embeddings.CommandLineFixtures;
import opennlp.tools.cmdline.TerminateToolException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * {@link AssembleModelTool} on model directories: what it prints, which files it writes and
 * keeps, and the exit code and message of each failure.
 */
class AssembleModelToolTest {

  private static final String WORDPIECE_SUMMARY =
      "Assembled and verified a WordPiece model: 5 rows, dimension 3";

  private final ToolConsole console = new ToolConsole();

  /**
   * Runs the tool and returns how it terminated.
   *
   * @param args The tool arguments.
   * @return The exception that ended the run.
   */
  private TerminateToolException terminate(String... args) {
    return assertThrows(TerminateToolException.class, () -> new AssembleModelTool().run(args));
  }

  /** Runs the AssembleModel example of the manual on a WordPiece distillation. */
  @Test
  void testDerivesTheWordpieceFilesAndPrintsWhatItWrote(@TempDir Path dir) throws IOException {
    CommandLineFixtures.writeWordpieceDistillation(dir);

    assertEquals(List.of("Wrote vocab.txt derived from tokenizer.json",
            "Wrote tokenizer_config.json derived from tokenizer.json", WORDPIECE_SUMMARY),
        console.run(new AssembleModelTool(), "-modelDir", dir.toString()));
    assertEquals(List.of("[PAD]", "[UNK]", "hello", "world", "cat"),
        Files.readAllLines(dir.resolve("vocab.txt")));
  }

  @Test
  void testKeepsAnExistingFileAndOnlyVerifiesOnASecondRun(@TempDir Path dir) throws IOException {
    CommandLineFixtures.writeWordpieceDistillation(dir);
    final String cased = "{\"do_lower_case\": false}";
    Files.writeString(dir.resolve("tokenizer_config.json"), cased);

    assertEquals(List.of("Wrote vocab.txt derived from tokenizer.json", WORDPIECE_SUMMARY),
        console.run(new AssembleModelTool(), "-modelDir", dir.toString()));
    assertEquals(List.of(WORDPIECE_SUMMARY),
        console.run(new AssembleModelTool(), "-modelDir", dir.toString()));
    assertEquals(cased, Files.readString(dir.resolve("tokenizer_config.json")));
  }

  @Test
  void testVerifiesASentencePieceModelWithTerms(@TempDir Path dir) throws IOException {
    CommandLineFixtures.writeSentencePieceDistillation(dir, List.of("coffee beans", "green tea"));

    assertEquals(
        List.of("Assembled and verified a SentencePiece model: 298 rows plus 2 terms, dimension 4"),
        console.run(new AssembleModelTool(), "-modelDir", dir.toString()));
  }

  @Test
  void testCountsASingleTermInTheSingular(@TempDir Path dir) throws IOException {
    CommandLineFixtures.writeSentencePieceDistillation(dir, List.of("coffee beans"));

    assertEquals(
        List.of("Assembled and verified a SentencePiece model: 298 rows plus 1 term, dimension 4"),
        console.run(new AssembleModelTool(), "-modelDir", dir.toString()));
  }

  @Test
  void testRejectsAModelDirectoryThatDoesNotExist(@TempDir Path dir) {
    final Path missing = dir.resolve("missing");

    final TerminateToolException e = terminate("-modelDir", missing.toString());

    assertEquals(1, e.getCode());
    assertEquals("Model directory does not exist or is not a directory: " + missing,
        e.getMessage());
  }

  @Test
  void testRejectsAFileAsTheModelDirectory(@TempDir Path dir) throws IOException {
    final Path file = Files.writeString(dir.resolve("model.safetensors"), "");

    final TerminateToolException e = terminate("-modelDir", file.toString());

    assertEquals(1, e.getCode());
    assertEquals("Model directory does not exist or is not a directory: " + file, e.getMessage());
  }

  @Test
  void testRejectsADirectoryWithoutADistillation(@TempDir Path dir) {
    final TerminateToolException e = terminate("-modelDir", dir.toString());

    assertEquals(1, e.getCode());
    assertEquals("Model directory " + dir + " has no model.safetensors; it does not look like a "
        + "distilled model directory", e.getMessage());
  }

  @Test
  void testRejectsATokenizerFamilyItCannotAssemble(@TempDir Path dir) throws IOException {
    CommandLineFixtures.writeWordpieceDistillation(dir);
    final Path tokenizer = dir.resolve("tokenizer.json");
    Files.writeString(tokenizer,
        Files.readString(tokenizer).replace("\"type\":\"WordPiece\"", "\"type\":\"BPE\""));

    final TerminateToolException e = terminate("-modelDir", dir.toString());

    assertEquals(1, e.getCode());
    assertEquals(tokenizer + " has a 'BPE' tokenizer model; only WordPiece and Unigram "
        + "(SentencePiece) distillations are supported", e.getMessage());
  }

  @Test
  void testRejectsAMisspelledOptionWithTheHelp() {
    final TerminateToolException e = terminate("-model", "model");

    assertEquals(1, e.getCode());
    assertEquals("Missing mandatory parameter: -modelDir, unrecognized parameters encountered: "
        + "[-model]\n" + new AssembleModelTool().getHelp(), e.getMessage());
  }
}
