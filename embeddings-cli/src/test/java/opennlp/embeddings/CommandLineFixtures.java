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
package opennlp.embeddings;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * The teacher and model directories the command line tests run on, written by the shared
 * embeddings-core test fixtures, which are package-private there.
 */
public final class CommandLineFixtures {

  /** The content tokens of the lookup teacher, at ids 4 to 7 after its four special tokens. */
  public static final List<String> TEACHER_TOKENS =
      List.of("coffee", "espresso", "tea", "history");

  /** Not instantiable. */
  private CommandLineFixtures() {
  }

  /**
   * Writes a lower-casing WordPiece teacher whose ONNX graph gives each of its eight token ids a
   * fixed 4-dimensional hidden state: {@code [PAD]}, {@code [UNK]}, {@code [CLS]} and
   * {@code [SEP]}, then {@link #TEACHER_TOKENS}.
   *
   * @param directory The teacher directory; created when missing.
   * @return The teacher directory.
   * @throws IOException Thrown if a file cannot be written.
   */
  public static Path writeLookupTeacher(Path directory) throws IOException {
    DistillationFixtures.writeWordpieceTeacher(directory, TEACHER_TOKENS);
    EmbeddingTestFixtures.writeLookupTeacherOnnxModel(
        Files.createDirectories(directory.resolve("onnx")));
    return directory;
  }

  /**
   * Writes a WordPiece teacher whose ONNX graph returns vectors as long as the batch is large,
   * so the teacher fails on the second batch of a distillation.
   *
   * @param directory The teacher directory; created when missing.
   * @return The teacher directory.
   * @throws IOException Thrown if a file cannot be written.
   */
  public static Path writeFailingTeacher(Path directory) throws IOException {
    DistillationFixtures.writeWordpieceTeacher(directory, List.of("hello", "world"));
    EmbeddingTestFixtures.writeVariableDimensionOnnxModel(
        Files.createDirectories(directory.resolve("onnx")));
    return directory;
  }

  /**
   * Writes the files a WordPiece distillation leaves: {@code tokenizer.json},
   * {@code config.json} and a 5 by 3 {@code model.safetensors}, without {@code vocab.txt} and
   * {@code tokenizer_config.json}.
   *
   * @param directory An existing directory.
   * @return The directory.
   * @throws IOException Thrown if a file cannot be written.
   */
  public static Path writeWordpieceDistillation(Path directory) throws IOException {
    return ModelAssemblerTest.writeWordpieceDistillation(directory);
  }

  /**
   * Writes a SentencePiece model directory with a trained {@code sentencepiece.bpe.model}, a
   * Unigram {@code tokenizer.json}, a {@code config.json} and a matrix of dimension 4, with one
   * extra row per term.
   *
   * @param directory An existing directory.
   * @param terms     The terms in row order; empty for none.
   * @return The directory.
   * @throws IOException Thrown if a file cannot be written.
   */
  public static Path writeSentencePieceDistillation(Path directory, List<String> terms)
      throws IOException {
    EmbeddingTestFixtures.writeSentencePieceDirectory(directory, terms);
    Files.writeString(directory.resolve(ModelFileNames.CONFIG),
        "{\"model_type\":\"model2vec\",\"normalize\":true}");
    return directory;
  }
}
