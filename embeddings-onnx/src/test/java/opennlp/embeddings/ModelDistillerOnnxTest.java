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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.embeddings.EmbeddingException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The distiller with a teacher run by ONNX Runtime: the encoder's own check of the hidden
 * dimension stops the distillation before output is written. The pipeline itself is tested in
 * embeddings-core with a lookup teacher.
 */
class ModelDistillerOnnxTest {

  /**
   * Rejects changes in teacher vector length before creating output files. The graph's hidden
   * dimension is its batch size: 1 for the first vocabulary row, 3 for the other three.
   *
   * @param directory The test directory.
   * @throws IOException Thrown if a fixture file cannot be written.
   */
  @Test
  void testRejectsChangingTeacherDimension(@TempDir Path directory) throws IOException {
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(
        directory.resolve("teacher"), List.of("hello", "world"));
    EmbeddingTestFixtures.writeVariableDimensionOnnxModel(
        Files.createDirectories(teacher.resolve("onnx")));
    final Path output = directory.resolve("output");

    final EmbeddingException error = assertThrows(EmbeddingException.class,
        () -> new ModelDistiller(1, null).distill(teacher, output));

    assertEquals("ONNX output 'last_hidden_state' has hidden dimension 3, expected 1 from the "
        + "initial batch", error.getMessage());
    assertFalse(Files.exists(output));
  }
}
