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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests how {@link ModelQuantizer} treats a malformed source matrix: as a format error of the
 * safetensors file, before anything is written.
 */
class ModelQuantizerTest {

  private static final long SEED = 7L;

  @Test
  void testRejectsAMissingModelDirectoryArgument() {
    assertEquals("modelDirectory must not be null", assertThrows(
        IllegalArgumentException.class, () -> ModelQuantizer.quantize(null, 4, SEED))
        .getMessage());
  }

  @Test
  void testRejectsAModelDirectoryThatIsNotADirectory(@TempDir Path dir) throws IOException {
    final Path file = Files.writeString(dir.resolve("file.txt"), "not a directory");

    assertEquals("Model directory does not exist or is not a directory: " + file,
        assertThrows(IllegalArgumentException.class,
            () -> ModelQuantizer.quantize(file, 4, SEED)).getMessage());
  }

  @ParameterizedTest
  @ValueSource(floats = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
  void testRejectsANonFiniteMatrixValueAsAFormatError(float value, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve(ModelFileNames.SAFETENSORS);
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{1f, 2f}, {3f, value}}));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> ModelQuantizer.quantize(dir, 4, SEED));

    assertEquals("Embedding matrix 'embeddings' in " + file + " holds the non-finite value "
        + value + " in row 1; the matrix is corrupt", e.getMessage());
    assertFalse(Files.exists(dir.resolve(ModelFileNames.QUANTIZED)));
  }

  @ParameterizedTest
  @ValueSource(floats = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
  void testRejectsANonFiniteWeightAsAFormatError(float value, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve(ModelFileNames.SAFETENSORS);
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{1f, 2f}, {3f, 4f}}),
        SafetensorsTestFiles.vector(StaticEmbeddingModel.WEIGHTS_TENSOR_NAME,
            new float[] {1f, value}));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> ModelQuantizer.quantize(dir, 4, SEED));

    assertEquals("Tensor 'weights' in " + file + " holds the non-finite value " + value
        + " in row 1; the tensor is corrupt", e.getMessage());
    assertFalse(Files.exists(dir.resolve(ModelFileNames.QUANTIZED)));
  }

  @ParameterizedTest
  @CsvSource({"0, 4", "3, 0"})
  void testRejectsAnEmptyMatrixAsAFormatError(int rows, int dimension, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve(ModelFileNames.SAFETENSORS);
    SafetensorsTestFiles.write(file, new SafetensorsTestFiles.Tensor("embeddings",
        new int[] {rows, dimension}, new float[0]));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> ModelQuantizer.quantize(dir, 4, SEED));

    assertEquals("Embedding matrix 'embeddings' in " + file + " has shape [" + rows + ", "
        + dimension + "]; a quantized matrix needs at least one row and one column",
        e.getMessage());
  }

  @Test
  void testRejectsAnEmptyTokenMappingAsAFormatError(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(ModelFileNames.SAFETENSORS);
    SafetensorsTestFiles.writeWithMapping(file, new float[][] {{1f, 2f}}, new long[0]);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> ModelQuantizer.quantize(dir, 4, SEED));

    assertEquals("Tensor 'mapping' in " + file + " maps no token; a quantized matrix needs at "
        + "least one row", e.getMessage());
  }

  @Test
  void testRejectsANonFiniteValueInAStoredRowOfAMappedTable(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve(ModelFileNames.SAFETENSORS);
    // No token points at row 1, but a corrupt stored row still marks a corrupt file.
    SafetensorsTestFiles.writeWithMapping(file,
        new float[][] {{1f, 2f}, {Float.NaN, 0f}}, new long[] {0, 0, 0});

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> ModelQuantizer.quantize(dir, 4, SEED));

    assertEquals("Embedding matrix 'embeddings' in " + file + " holds the non-finite value "
        + "NaN in row 1; the matrix is corrupt", e.getMessage());
  }
}
