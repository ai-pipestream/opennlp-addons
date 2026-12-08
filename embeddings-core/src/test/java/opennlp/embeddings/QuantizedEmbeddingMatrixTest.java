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
import java.util.Random;
import java.util.stream.Stream;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests quantized matrix encoding, storage, pooling, and scoring.
 */
class QuantizedEmbeddingMatrixTest {

  private static final int ROWS = 50;
  private static final int DIMENSION = 300;
  private static final long SEED = 12345L;

  /**
   * {@return a deterministic random test matrix with varied row norms}
   */
  private float[] testMatrix() {
    final Random random = new Random(42);
    final float[] matrix = new float[ROWS * DIMENSION];
    for (int row = 0; row < ROWS; row++) {
      // Vary the norms to exercise per-row scaling.
      final float rowScale = 0.1f + 3f * random.nextFloat();
      for (int d = 0; d < DIMENSION; d++) {
        matrix[row * DIMENSION + d] = rowScale * (float) random.nextGaussian();
      }
    }
    return matrix;
  }

  // Minimum reconstruction quality for the deterministic fixture at each bit width.
  @ParameterizedTest
  @CsvSource({"2, 0.92", "3, 0.97", "4, 0.99"})
  void testReconstructionQualityPerBitWidth(int bits, double threshold) {
    final float[] matrix = testMatrix();
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, bits, SEED);
    double cosineSum = 0;
    for (int row = 0; row < ROWS; row++) {
      final float[] decoded = quantized.decodeRow(row);
      cosineSum += ModelQuantizer.cosine(matrix, row * DIMENSION, DIMENSION, decoded);
    }
    final double meanCosine = cosineSum / ROWS;
    assertTrue(meanCosine >= threshold, bits + " bits reconstructed a mean cosine of "
        + meanCosine + ", below the acceptable " + threshold);
  }

  /**
   * The decoded row is the least-squares fit of the grid codes to the rotated row, so for a
   * power-of-two dimension, where nothing is cut off after the inverse rotation, it is the
   * orthogonal projection of the original row onto its decoded direction: the residual is
   * orthogonal to the decoded row, and the decoded row is never longer than the original.
   *
   * @param bits The bit width.
   */
  @ParameterizedTest
  @ValueSource(ints = {2, 3, 4})
  void testDecodedRowIsTheLeastSquaresProjectionOfTheOriginal(int bits) {
    final int rows = 20;
    final int dimension = 256;
    final Random random = new Random(bits);
    final float[] matrix = new float[rows * dimension];
    for (int i = 0; i < matrix.length; i++) {
      matrix[i] = (float) random.nextGaussian();
    }
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, rows, dimension, bits, SEED);
    for (int row = 0; row < rows; row++) {
      final float[] decoded = quantized.decodeRow(row);
      double originalDotDecoded = 0;
      double decodedSquares = 0;
      double originalSquares = 0;
      for (int d = 0; d < dimension; d++) {
        final double original = matrix[row * dimension + d];
        originalDotDecoded += original * decoded[d];
        decodedSquares += (double) decoded[d] * decoded[d];
        originalSquares += original * original;
      }
      assertEquals(decodedSquares, originalDotDecoded, 1e-4 * decodedSquares,
          "the residual of row " + row + " must be orthogonal to its decoded row");
      assertTrue(decodedSquares <= originalSquares * (1 + 1e-6),
          "the decoded row " + row + " must not be longer than the original");
    }
  }

  /**
   * For rows whose rotated coordinates are near standard normal, as the rotation makes them,
   * the mean cosine between a row and its decoded row is the square root of one minus the
   * mean squared error of the grid, which Max's table gives as 0.1175, 0.03454 and 0.009497
   * for 2, 3 and 4 bits: about 0.94, 0.98 and 0.995.
   *
   * @param bits       The bit width.
   * @param distortion The grid's mean squared error over the standard normal.
   */
  @ParameterizedTest
  @CsvSource({"2, 0.1175", "3, 0.03454", "4, 0.009497"})
  void testMeanCosineFollowsTheGridDistortion(int bits, double distortion) {
    final int rows = 500;
    final int dimension = 256;
    final Random random = new Random(42);
    final float[] matrix = new float[rows * dimension];
    for (int i = 0; i < matrix.length; i++) {
      matrix[i] = (float) random.nextGaussian();
    }
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, rows, dimension, bits, SEED);
    double cosineSum = 0;
    for (int row = 0; row < rows; row++) {
      cosineSum += ModelQuantizer.cosine(matrix, row * dimension, dimension,
          quantized.decodeRow(row));
    }

    assertEquals(Math.sqrt(1 - distortion), cosineSum / rows, 0.003);
  }

  /**
   * The rotation is fixed by the seed, so a row that it maps onto a single coordinate is the
   * worst case: the grid's outermost level stands for that coordinate and the levels nearest
   * zero for all others. At 256 dimensions the cosine between the row and its decoded row is
   * {@code L/sqrt(L^2 + 255 l^2)} for the outermost level {@code L} and innermost {@code l}:
   * about 0.20, 0.48 and 0.80 for 2, 3 and 4 bits.
   *
   * @param bits     The bit width.
   * @param expected The expected cosine.
   */
  @ParameterizedTest
  @CsvSource({"2, 0.2045", "3, 0.4818", "4, 0.7999"})
  void testRowRotatedOntoOneCoordinateIsTheWorstCase(int bits, double expected) {
    final int dimension = 256;
    final double[] spike = new double[dimension];
    spike[17] = 1;
    new HadamardRotation(dimension, SEED).inverse(spike);
    final float[] row = new float[dimension];
    for (int d = 0; d < dimension; d++) {
      row[d] = (float) spike[d];
    }
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(row, 1, dimension, bits, SEED);

    assertEquals(expected, ModelQuantizer.cosine(row, 0, dimension, quantized.decodeRow(0)),
        1e-3);
  }

  @Test
  void testRotatedDotEqualsOriginalSpaceDot() {
    final float[] matrix = testMatrix();
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 4, SEED);
    final Random random = new Random(7);
    final float[] query = new float[DIMENSION];
    for (int d = 0; d < DIMENSION; d++) {
      query[d] = (float) random.nextGaussian();
    }
    final double[] rotatedQuery = quantized.rotate(query);
    for (int row = 0; row < ROWS; row++) {
      final float[] decoded = quantized.decodeRow(row);
      double originalDot = 0;
      for (int d = 0; d < DIMENSION; d++) {
        originalDot += (double) decoded[d] * query[d];
      }
      assertEquals(originalDot, quantized.dotRotated(row, rotatedQuery),
          1e-3 * (1 + Math.abs(originalDot)),
          "the rotation is orthonormal, so rotated-space and original-space dots must agree");
    }
  }

  @Test
  void testRowNormIsTheDecodedRowsNorm() {
    final float[] matrix = testMatrix();
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 3, SEED);
    for (int row = 0; row < ROWS; row++) {
      final float[] decoded = quantized.decodeRow(row);
      double sumOfSquares = 0;
      for (final float value : decoded) {
        sumOfSquares += (double) value * value;
      }
      final double decodedNorm = Math.sqrt(sumOfSquares);
      assertEquals(decodedNorm, quantized.rowNorm(row), 1e-3 * (1 + decodedNorm));
    }
  }

  @Test
  void testPoolingInRotatedSpaceEqualsPoolingDecodedRows() {
    final float[] matrix = testMatrix();
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 4, SEED);
    final double[] rotatedSum = new double[quantized.paddedDimension()];
    quantized.addRowRotated(0, 1f, rotatedSum);
    quantized.addRowRotated(1, 2.5f, rotatedSum);
    quantized.addRowRotated(2, -0.5f, rotatedSum);
    final double[] pooled = quantized.toOriginal(rotatedSum);
    final float[] row0 = quantized.decodeRow(0);
    final float[] row1 = quantized.decodeRow(1);
    final float[] row2 = quantized.decodeRow(2);
    final double[] expected = new double[DIMENSION];
    for (int d = 0; d < DIMENSION; d++) {
      expected[d] = row0[d] + 2.5 * row1[d] - 0.5 * row2[d];
    }
    assertArrayEquals(expected, pooled, 1e-3,
        "rotation is linear, so pooling commutes with it");
  }

  /**
   * Requires a negated matrix to decode to the exact negation of the matrix's decode. The
   * rotation is linear and the optimal grid of a symmetric density is symmetric, so the sign of
   * a row must not change how it is quantized.
   *
   * @param bits The quantization width.
   */
  @ParameterizedTest
  @ValueSource(ints = {2, 3, 4})
  void testNegatedRowDecodesToTheNegatedDecode(int bits) {
    final float[] matrix = testMatrix();
    final float[] negated = new float[matrix.length];
    for (int i = 0; i < matrix.length; i++) {
      negated[i] = -matrix[i];
    }
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, bits, SEED);
    final QuantizedEmbeddingMatrix mirrored =
        QuantizedEmbeddingMatrix.quantize(negated, ROWS, DIMENSION, bits, SEED);
    for (int row = 0; row < ROWS; row++) {
      final float[] decoded = quantized.decodeRow(row);
      final float[] expected = new float[DIMENSION];
      for (int d = 0; d < DIMENSION; d++) {
        expected[d] = -decoded[d];
      }
      assertArrayEquals(expected, mirrored.decodeRow(row), 0f, "row " + row);
      assertEquals(quantized.rowNorm(row), mirrored.rowNorm(row), 0.0, "row " + row);
    }
  }

  @Test
  void testZeroRowDecodesToZero() {
    final float[] matrix = new float[3 * 8];
    matrix[0] = 1f;
    matrix[2 * 8 + 5] = -2f;
    final QuantizedEmbeddingMatrix quantized =
        QuantizedEmbeddingMatrix.quantize(matrix, 3, 8, 2, SEED);
    assertArrayEquals(new float[8], quantized.decodeRow(1), 0f);
    assertEquals(0.0, quantized.rowNorm(1), 0.0);
  }

  @Test
  void testQuantizingIsDeterministic(@TempDir Path directory) throws IOException {
    final float[] matrix = testMatrix();
    final Path first = directory.resolve("first.bin");
    final Path second = directory.resolve("second.bin");
    QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 3, SEED).write(first);
    QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 3, SEED).write(second);
    assertArrayEquals(Files.readAllBytes(first), Files.readAllBytes(second),
        "the same matrix, bits, and seed must produce the same file bytes");
  }

  @Test
  void testWriteReadRoundTrip(@TempDir Path directory) throws IOException {
    final float[] matrix = testMatrix();
    final QuantizedEmbeddingMatrix written =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 4, SEED);
    final Path file = directory.resolve("matrix.bin");
    written.write(file);
    final QuantizedEmbeddingMatrix read = QuantizedEmbeddingMatrix.read(file);
    assertEquals(written.rowCount(), read.rowCount());
    assertEquals(written.dimension(), read.dimension());
    assertEquals(written.paddedDimension(), read.paddedDimension());
    assertEquals(written.bits(), read.bits());
    assertEquals(written.seed(), read.seed());
    for (int row = 0; row < ROWS; row++) {
      assertArrayEquals(written.decodeRow(row), read.decodeRow(row), 0f,
          "a read matrix must decode exactly like the written one");
    }
    // Writing the decoded matrix again must not change the file bytes.
    final Path rewritten = directory.resolve("rewritten.bin");
    read.write(rewritten);
    assertArrayEquals(Files.readAllBytes(file), Files.readAllBytes(rewritten));
  }

  @Test
  void testQuantizedFileIsSmallerThanTheFloatMatrix(@TempDir Path directory)
      throws IOException {
    final float[] matrix = testMatrix();
    final Path file = directory.resolve("matrix.bin");
    QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 4, SEED).write(file);
    final long floatBytes = (long) ROWS * DIMENSION * Float.BYTES;
    // 4 bits over the padded dimension (512 for 300) plus scale and norm metadata per row:
    // still far under half the float size; at equal dimensions the ratio approaches 8x.
    assertTrue(Files.size(file) < floatBytes / 2,
        "the 4-bit file (" + Files.size(file) + " bytes) must be well under half the float "
            + "matrix (" + floatBytes + " bytes)");
  }

  @Test
  void testPoolingWeightsRoundTripThroughTheFile(@TempDir Path directory) throws IOException {
    final float[] matrix = testMatrix();
    final float[] weights = new float[ROWS];
    for (int row = 0; row < ROWS; row++) {
      weights[row] = 0.5f + row / 100f;
    }
    final QuantizedEmbeddingMatrix withWeights =
        QuantizedEmbeddingMatrix.quantize(matrix, ROWS, DIMENSION, 4, SEED)
            .withPoolingWeights(weights);
    final Path file = directory.resolve("weighted.bin");
    withWeights.write(file);
    final QuantizedEmbeddingMatrix read = QuantizedEmbeddingMatrix.read(file);
    assertArrayEquals(weights, read.poolingWeights(), 0f);
    // Writing the decoded matrix again must preserve the weight bytes.
    final Path rewritten = directory.resolve("rewritten.bin");
    read.write(rewritten);
    assertArrayEquals(Files.readAllBytes(file), Files.readAllBytes(rewritten));
    // Without weights the accessor answers null and the file omits the block.
    final QuantizedEmbeddingMatrix withoutWeights = withWeights.withPoolingWeights(null);
    assertNull(withoutWeights.poolingWeights());
    assertTrue(Files.size(file) > sizeWithoutWeights(directory, withoutWeights),
        "the weights block must add to the file size");
  }

  /**
   * {@return the file size of a matrix written without weights}
   *
   * @param directory The directory to write into.
   * @param matrix    The matrix to write.
   */
  private long sizeWithoutWeights(Path directory, QuantizedEmbeddingMatrix matrix)
      throws IOException {
    final Path file = directory.resolve("unweighted.bin");
    matrix.write(file);
    return Files.size(file);
  }

  /**
   * {@return every invalid call of the public API, with the message it must fail with} The
   * matrix the calls use has 4 rows of dimension 8, which is also its padded dimension.
   */
  static Stream<Arguments> invalidCalls() {
    final QuantizedEmbeddingMatrix matrix =
        QuantizedEmbeddingMatrix.quantize(new float[4 * 8], 4, 8, 2, SEED);
    final float[] twoByFour = new float[2 * 4];
    final float[] nonFinite = new float[2 * 4];
    nonFinite[5] = Float.NaN;
    return Stream.of(
        invalid("quantize without a matrix", "rowMajor must not be null",
            () -> QuantizedEmbeddingMatrix.quantize(null, 2, 4, 2, SEED)),
        invalid("quantize no rows", "rowCount must be positive",
            () -> QuantizedEmbeddingMatrix.quantize(twoByFour, 0, 4, 2, SEED)),
        invalid("quantize no columns", "dimension must be positive",
            () -> QuantizedEmbeddingMatrix.quantize(twoByFour, 2, 0, 2, SEED)),
        invalid("quantize a short matrix", "rowMajor has 8 floats but 2 rows of dimension 5 "
            + "need 10", () -> QuantizedEmbeddingMatrix.quantize(twoByFour, 2, 5, 2, SEED)),
        invalid("quantize at 1 bit", "bits must be between 2 and 4, got 1",
            () -> QuantizedEmbeddingMatrix.quantize(twoByFour, 2, 4, 1, SEED)),
        invalid("quantize at 5 bits", "bits must be between 2 and 4, got 5",
            () -> QuantizedEmbeddingMatrix.quantize(twoByFour, 2, 4, 5, SEED)),
        invalid("quantize a non-finite value", "Row 1 has a non-finite value at dimension 1: "
            + "NaN; a quantized matrix cannot represent it",
            () -> QuantizedEmbeddingMatrix.quantize(nonFinite, 2, 4, 2, SEED)),
        invalid("weights of the wrong length", "weights has 3 values but this matrix has 4 "
            + "rows", () -> matrix.withPoolingWeights(new float[3])),
        invalid("a non-finite weight", "Weight for row 2 is not finite: NaN",
            () -> matrix.withPoolingWeights(new float[] {1f, 2f, Float.NaN, 4f})),
        invalid("rotate without a vector", "vector must not be null",
            () -> matrix.rotate(null)),
        invalid("rotate a short vector", "vector has length 7 but this matrix has dimension 8",
            () -> matrix.rotate(new float[7])),
        invalid("toOriginal without a vector", "rotated must not be null",
            () -> matrix.toOriginal(null)),
        invalid("toOriginal of a short vector", "rotated has length 7 but this matrix's padded "
            + "dimension is 8", () -> matrix.toOriginal(new double[7])),
        invalid("addRowRotated of a negative row", "row must be between 0 and 3, got -1",
            () -> matrix.addRowRotated(-1, 1f, new double[8])),
        invalid("addRowRotated without a sum", "sum must not be null",
            () -> matrix.addRowRotated(0, 1f, null)),
        invalid("addRowRotated onto a short sum", "sum has length 7 but this matrix's padded "
            + "dimension is 8", () -> matrix.addRowRotated(0, 1f, new double[7])),
        invalid("dotRotated of a row past the end", "row must be between 0 and 3, got 4",
            () -> matrix.dotRotated(4, new double[8])),
        invalid("dotRotated without a query", "rotatedQuery must not be null",
            () -> matrix.dotRotated(0, null)),
        invalid("dotRotated of a short query", "rotatedQuery has length 7 but this matrix's "
            + "padded dimension is 8", () -> matrix.dotRotated(0, new double[7])),
        invalid("rowNorm of a negative row", "row must be between 0 and 3, got -1",
            () -> matrix.rowNorm(-1)),
        invalid("decodeRow of a row past the end", "row must be between 0 and 3, got 4",
            () -> matrix.decodeRow(4)),
        invalid("write without a file", "file must not be null", () -> matrix.write(null)),
        invalid("read without a file", "file must not be null",
            () -> QuantizedEmbeddingMatrix.read(null)));
  }

  /**
   * {@return the arguments of one invalid call}
   *
   * @param call    The call's description, the test's display name.
   * @param message The message the call must fail with.
   * @param action  The call.
   */
  private static Arguments invalid(String call, String message, Executable action) {
    return Arguments.of(Named.of(call, action), message);
  }

  @ParameterizedTest
  @MethodSource("invalidCalls")
  void testRejectsAnInvalidArgumentWithItsMessage(Executable call, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, call).getMessage());
  }

  @Test
  void testReadRejectsADimensionLargerThanTheFileBeforeSizingRows(@TempDir Path directory)
      throws IOException {
    // A dimension of 2^29 would make the packed bits of a row overflow an int; the reader
    // compares it with the file length first and never sizes a row from it.
    final Path file = directory.resolve("matrix.bin");
    QuantizedEmbeddingMatrix.quantize(new float[] {1f, 2f, 3f, 4f}, 1, 4, 4, SEED).write(file);
    final byte[] bytes = Files.readAllBytes(file);
    // dimension is the third big-endian int: after magic[4] and rowCount[4], at offset 8.
    final int overflowingDimension = 1 << 29;
    bytes[8] = (byte) (overflowingDimension >>> 24);
    bytes[9] = (byte) (overflowingDimension >>> 16);
    bytes[10] = (byte) (overflowingDimension >>> 8);
    bytes[11] = (byte) overflowingDimension;
    final Path patched = directory.resolve("overflow.bin");
    Files.write(patched, bytes);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> QuantizedEmbeddingMatrix.read(patched));

    assertEquals(patched + " declares 1 rows and dimension 536870912 but has only "
        + bytes.length + " bytes", e.getMessage());
  }
}
