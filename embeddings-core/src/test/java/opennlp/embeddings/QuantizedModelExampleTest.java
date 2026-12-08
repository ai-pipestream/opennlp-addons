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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the code examples of the manual's quantized models section and checks what the section
 * says about them.
 */
class QuantizedModelExampleTest {

  @Test
  void testQuantizesAModelDirectory(@TempDir Path modelDirectory) throws IOException {
    EmbeddingTestFixtures.writeSearchDirectory(modelDirectory);
    final float[] floatVector = StaticEmbeddingModel.load(modelDirectory).embed("espresso tea");

    // The manual's listing.
    ModelQuantizer.Result result = ModelQuantizer.quantize(modelDirectory, 4, 0L);
    Files.delete(modelDirectory.resolve("model.safetensors"));

    StaticEmbeddingModel model = StaticEmbeddingModel.load(modelDirectory);
    float[] vector = model.embed("espresso tea");

    // The result describes the file on disk: the rows, the bit width, both file sizes, and the
    // reconstruction quality measured by reading the written file back.
    assertEquals(model.vocabularySize(), result.rowCount());
    assertEquals(2, result.dimension());
    assertEquals(4, result.bits());
    assertFalse(result.hasWeights());
    assertEquals(Files.size(modelDirectory.resolve("model.quantized")), result.quantizedBytes());
    assertEquals(result.rowCount(), result.sampledRows());
    assertTrue(result.meanCosine() > 0.99, "mean cosine " + result.meanCosine());
    // The quantized model embeds like the float model, up to the quantization error.
    assertTrue(ModelQuantizer.cosine(floatVector, 0, 2, vector) > 0.99);
  }

  @Test
  void testPoolsAndScoresInRotatedSpace(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("table.quantized");

    // The manual's listing.
    float[] rows = {
        1f, 0f, 0f,
        0f, 1f, 0f,
        0.6f, 0.8f, 0f
    };
    QuantizedEmbeddingMatrix matrix = QuantizedEmbeddingMatrix.quantize(rows, 3, 3, 4, 0L);
    matrix.write(file);
    QuantizedEmbeddingMatrix read = QuantizedEmbeddingMatrix.read(file);

    // Pool rows 0 and 1: add them in rotated space, then map the sum back once.
    double[] sum = new double[read.paddedDimension()];
    read.addRowRotated(0, 1f, sum);
    read.addRowRotated(1, 1f, sum);
    double[] pooled = read.toOriginal(sum);

    // Score row 2 against a query without leaving rotated space.
    double[] query = read.rotate(new float[] {1f, 0f, 0f});
    double cosine = read.dotRotated(2, query) / read.rowNorm(2);

    // The rotation pads the three columns to four.
    assertEquals(4, read.paddedDimension());
    // A one-hot row spreads evenly over the rotated coordinates and the grid is symmetric, so
    // it decodes exactly.
    assertArrayEquals(new double[] {1, 1, 0}, pooled, 1e-6);
    // Scoring in rotated space gives the decoded row's score.
    final float[] decoded = read.decodeRow(2);
    assertEquals(decoded[0] / read.rowNorm(2), cosine, 1e-6);
    // Row 2 decodes to about (0.63, 0.77, 0): four rotated coordinates leave little to average
    // the rounding over, so the score is 0.63 where the float row scores 0.6.
    assertArrayEquals(new float[] {0.63f, 0.77f, 0f}, decoded, 0.005f);
    assertEquals(0.63, cosine, 0.005);
  }
}
