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

import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Arrays;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

/**
 * Verifies the loader contract of {@link QuantizedEmbeddingMatrix#read(Path)}: malformed
 * file content produces a checked {@link InvalidFormatException} before an unchecked exception
 * or an allocation failure.
 */
class QuantizedMatrixFormatTest {

  /** The on-disk magic of a quantized matrix, as written by the writer. */
  private static final int MAGIC = 0x4F4E5132;

  /**
   * Rejects a file of another format version, "ONQ1" or "ONQ3", or of another format altogether.
   *
   * @param magic The first four bytes of the file, as a big-endian int.
   * @param shown The magic as the message shows it.
   */
  @ParameterizedTest
  @CsvSource({"1330532657, 4f4e5131", "1330532659, 4f4e5133", "-889275714, cafebabe"})
  void testAnotherMagicIsRejectedAsFormatError(int magic, String shown, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("other-magic.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(magic);
    }

    assertFormatError(file + " is not a quantized embedding matrix (magic 0x" + shown
        + ", expected 0x4f4e5132)", file);
  }

  @ParameterizedTest
  @ValueSource(ints = {0, -5, Integer.MIN_VALUE})
  void testARowCountBelowOneIsRejectedAsFormatError(int rowCount, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("no-rows.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeInt(rowCount);
    }

    assertFormatError(file + " declares " + rowCount + " rows; a quantized matrix has at least 1",
        file);
  }

  @ParameterizedTest
  @ValueSource(ints = {0, -1})
  void testADimensionBelowOneIsRejectedAsFormatError(int dimension, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("no-columns.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeInt(1);
      out.writeInt(dimension);
    }

    assertFormatError(file + " declares dimension " + dimension + "; a quantized matrix's "
        + "dimension is at least 1", file);
  }

  @Test
  void testALevelCountThatDisagreesWithTheBitWidthIsRejected(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("level-count.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeInt(1);
      out.writeInt(4);
      out.writeInt(4);
      out.writeLong(17L);
      out.writeInt(8);
    }

    assertFormatError(file + " declares 8 grid levels for 4 bits; expected 16", file);
  }

  @Test
  void testImplausibleRowCountFailsBeforeAllocating(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("huge-rows.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeInt(Integer.MAX_VALUE);
      out.writeInt(8);
      out.writeInt(4);
      out.writeLong(17L);
      out.writeInt(16);
    }
    assertFormatError(file + " declares 2147483647 rows and dimension 8 but has only 28 bytes",
        file);
  }

  @Test
  void testUnsupportedBitWidthIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("bad-bits.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeInt(1);
      out.writeInt(8);
      out.writeInt(7);
    }
    assertFormatError(file + " declares an unsupported bit width: bits must be between 2 and 4, "
        + "got 7", file);
  }

  @Test
  void testDeclaredPayloadBeyondFileSizeFailsBeforeAllocating(@TempDir Path dir)
      throws IOException {
    // A 1.1 MB file declaring 1,000,000 rows of 512 dimensions at 4 bits describes 256 MB of
    // packed codes plus 16 MB of scales and norms. Both dimensions individually pass a
    // "smaller than the file size" plausibility check, so the loader must hold the declared
    // total against the bytes actually present, before allocating anything row-sized.
    final Path file = dir.resolve("huge-payload.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeInt(1_000_000);
      out.writeInt(512);
      out.writeInt(4);
      out.writeLong(17L);
      out.writeInt(16);
      for (int i = 0; i < 16; i++) {
        out.writeFloat(i - 7.5f);
      }
      out.write(new byte[1_100_000 - 92]);
    }
    final InvalidFormatException e = assertTimeoutPreemptively(Duration.ofSeconds(10),
        () -> assertThrows(InvalidFormatException.class,
            () -> QuantizedEmbeddingMatrix.read(file)));
    // 28 header bytes, 16 levels of 4 bytes, a scale, a norm and 256 code bytes per row, and
    // the weight flag.
    assertEquals(file + " declares 1000000 rows and dimension 512 at 4 bits, needing at least "
        + "272000093 bytes of scales, norms, and packed codes, but has only 1100000 bytes",
        e.getMessage());
  }

  @Test
  void testInvalidStoredGridIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    // The first grid level is the big-endian float at offset 28, after the six header fields.
    writeFloatNaN(bytes, 28);
    final Path patched = dir.resolve("bad-grid.quantized");
    Files.write(patched, bytes);
    assertFormatError(patched + " stores an invalid grid: Level 0 is not finite: NaN", patched);
  }

  @Test
  void testNonFiniteDecodedNormIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    // Row 0's decoded norm is the big-endian double at offset 100: 28 header bytes, 64 bytes of
    // grid levels, and 8 bytes for row 0's scale.
    writeDoubleNaN(bytes, 100);
    final Path patched = dir.resolve("bad-norm.quantized");
    Files.write(patched, bytes);
    assertFormatError(patched + " has an invalid decoded norm for row 0: NaN", patched);
  }

  @Test
  void testNegativeScaleIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    writeDouble(bytes, 92, -1.0);
    final Path patched = dir.resolve("negative-scale.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has an invalid scale for row 0: -1.0", patched);
  }

  /**
   * Rejects a scale that is not a finite number.
   *
   * @param scale The stored scale of row 0.
   * @param dir   The temporary directory.
   * @throws IOException Thrown if the fixture cannot be written.
   */
  @ParameterizedTest
  @ValueSource(doubles = {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY})
  void testNonFiniteScaleIsRejectedAsFormatError(double scale, @TempDir Path dir)
      throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    writeDouble(bytes, 92, scale);
    final Path patched = dir.resolve("non-finite-scale.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has an invalid scale for row 0: " + scale, patched);
  }

  @Test
  void testNegativeDecodedNormIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    writeDouble(bytes, 100, -1.0);
    final Path patched = dir.resolve("negative-norm.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has an invalid decoded norm for row 0: -1.0", patched);
  }

  @Test
  void testScaleThatWouldOverflowDecodingIsRejectedAsFormatError(@TempDir Path dir)
      throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    writeDouble(bytes, 92, Double.MAX_VALUE);
    final Path patched = dir.resolve("overflowing-scale.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has an invalid scale for row 0: " + Double.MAX_VALUE, patched);
  }

  @Test
  void testDecodedNormBeyondFloatVectorRangeIsRejectedAsFormatError(@TempDir Path dir)
      throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    writeDouble(bytes, 100, Double.MAX_VALUE);
    final Path patched = dir.resolve("overflowing-norm.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has an invalid decoded norm for row 0: " + Double.MAX_VALUE,
        patched);
  }

  @Test
  void testZeroScaleWithPositiveNormIsRejectedAsFormatError(@TempDir Path dir)
      throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    writeDouble(bytes, 92, 0.0);
    final Path patched = dir.resolve("inconsistent-zero-scale.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has zero scale but positive decoded norm for row 0: "
        + ByteBuffer.wrap(bytes).getDouble(100), patched);
  }

  @Test
  void testNonFinitePoolingWeightIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("valid-weights.quantized");
    QuantizedEmbeddingMatrix.quantize(new float[] {1f, 2f, 3f, 4f}, 1, 4, 4, 17L)
        .withPoolingWeights(new float[] {2f})
        .write(file);
    final byte[] bytes = Files.readAllBytes(file);
    // Row 0's pooling weight is the big-endian float at offset 109, right after the weight
    // presence flag at offset 108.
    writeFloatNaN(bytes, 109);
    final Path patched = dir.resolve("bad-weight.quantized");
    Files.write(patched, bytes);
    assertFormatError(patched + " has a non-finite pooling weight for row 0: NaN", patched);
  }

  @Test
  void testPoolingWeightsDeclaredBeyondFileSizeAreRejectedAsFormatError(@TempDir Path dir)
      throws IOException {
    final Path file = validFile(dir);
    final byte[] bytes = Files.readAllBytes(file);
    // Flipping the presence flag at offset 108 declares per-row pooling weights the file does
    // not contain, so the declared total exceeds the file size.
    bytes[108] = 1;
    final Path patched = dir.resolve("flagged-weights.quantized");
    Files.write(patched, bytes);
    assertFormatError(patched + " declares per-row pooling weights, needing at least 115 bytes "
        + "in total, but has only 111 bytes", patched);
  }

  @Test
  void testInvalidPoolingWeightFlagIsRejectedAsFormatError(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("valid-weights.quantized");
    QuantizedEmbeddingMatrix.quantize(new float[] {1f, 2f, 3f, 4f}, 1, 4, 4, 17L)
        .withPoolingWeights(new float[] {2f})
        .write(file);
    final byte[] bytes = Files.readAllBytes(file);
    bytes[108] = 2;
    final Path patched = dir.resolve("bad-weights-flag.quantized");
    Files.write(patched, bytes);

    assertFormatError(patched + " has invalid pooling-weight flag 2; expected 0 or 1", patched);
  }

  @Test
  void testATruncatedHeaderIsRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("short-header.quantized");
    try (DataOutputStream out = out(file)) {
      out.writeInt(MAGIC);
      out.writeShort(0);
    }

    assertFormatError(file + " is truncated: the file ends before its declared content", file);
  }

  @Test
  void testTrailingBytesAreRejectedAsFormatError(@TempDir Path dir) throws IOException {
    final byte[] bytes = Files.readAllBytes(validFile(dir));
    final Path patched = dir.resolve("trailing.quantized");
    Files.write(patched, Arrays.copyOf(bytes, bytes.length + 1));

    assertFormatError(patched + " has trailing bytes after the declared content; it is not a "
        + "quantized matrix of this version", patched);
  }

  /**
   * Asserts that reading a file fails with an {@link InvalidFormatException} and a message.
   *
   * @param message The expected message.
   * @param file    The file to read.
   */
  private void assertFormatError(String message, Path file) {
    assertEquals(message, assertThrows(InvalidFormatException.class,
        () -> QuantizedEmbeddingMatrix.read(file)).getMessage());
  }

  /**
   * {@return a valid one-row, four-dimension, 4-bit quantized file without pooling weights}
   * Its layout is fixed: 28 header bytes, 64 bytes of grid levels, one double scale at offset
   * 92, one double decoded norm at offset 100, the weight presence flag at offset 108, and two
   * packed code bytes, 111 bytes in total.
   *
   * @param dir The directory to write into.
   * @throws IOException Thrown if writing fails.
   */
  private Path validFile(Path dir) throws IOException {
    final Path file = dir.resolve("valid.quantized");
    QuantizedEmbeddingMatrix.quantize(new float[] {1f, 2f, 3f, 4f}, 1, 4, 4, 17L).write(file);
    return file;
  }

  /**
   * Overwrites four bytes with the big-endian bits of {@code Float.NaN}.
   *
   * @param bytes  The file image to patch.
   * @param offset The offset of the float to replace.
   */
  private void writeFloatNaN(byte[] bytes, int offset) {
    final int nan = Float.floatToIntBits(Float.NaN);
    bytes[offset] = (byte) (nan >>> 24);
    bytes[offset + 1] = (byte) (nan >>> 16);
    bytes[offset + 2] = (byte) (nan >>> 8);
    bytes[offset + 3] = (byte) nan;
  }

  /** Overwrites eight bytes with the big-endian bits of {@link Double#NaN}. */
  private void writeDoubleNaN(byte[] bytes, int offset) {
    writeDouble(bytes, offset, Double.NaN);
  }

  private void writeDouble(byte[] bytes, int offset, double value) {
    final long bits = Double.doubleToLongBits(value);
    for (int i = 0; i < Long.BYTES; i++) {
      bytes[offset + i] = (byte) (bits >>> (56 - 8 * i));
    }
  }

  private DataOutputStream out(Path file) throws IOException {
    final OutputStream raw = Files.newOutputStream(file);
    return new DataOutputStream(raw);
  }
}
