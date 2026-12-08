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

import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SafetensorsFileTest {

  private static final String MODEL_FILE_NAME = "model.safetensors";

  // Builds the header JSON of a file holding one tensor, for tests that create headers with
  // invalid dtypes, shapes, or data_offsets.
  private String singleTensorHeader(String name, String dtype, String shape,
                                           long begin, long end) {
    return "{\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape
        + ",\"data_offsets\":[" + begin + "," + end + "]}}";
  }

  // Builds a safetensors file byte for byte: an 8-byte little-endian header length, the header
  // JSON verbatim, then the raw data bytes. Used by the negative tests whose headers
  // SafetensorsTestFiles validates its input; malformed fixtures are written directly here.
  private Path writeFile(Path dir, String name, String headerJson, byte[] data)
      throws IOException {
    final byte[] headerBytes = headerJson.getBytes(StandardCharsets.UTF_8);
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        .putLong(headerBytes.length).array());
    out.write(headerBytes);
    out.write(data);
    final Path file = dir.resolve(name);
    Files.write(file, out.toByteArray());
    return file;
  }

  private byte[] floatsToLittleEndianBytes(float... values) {
    final ByteBuffer buffer = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
    for (float value : values) {
      buffer.putFloat(value);
    }
    return buffer.array();
  }

  @Test
  void testRoundTripsAFloat32Matrix(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.matrix("weight", new float[][] {{1f, 2f, 3f}, {4f, 5f, 6f}}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(1, parsed.size());
    assertEquals(Set.of("weight"), parsed.tensorNames());
    final TensorInfo info = parsed.tensorInfo("weight");
    assertEquals("F32", info.dtype());
    assertArrayEquals(new int[] {2, 3}, info.shape());
    assertEquals(6, info.elementCount());
    assertArrayEquals(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, parsed.readFloat32("weight"));
  }

  @Test
  void testMultipleTensorsPreserveHeaderOrder(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.vector("first", new float[] {1f, 2f}),
        SafetensorsTestFiles.vector("second", new float[] {3f, 4f, 5f}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(List.of("first", "second"), List.copyOf(parsed.tensorNames()));
    assertArrayEquals(new float[] {1f, 2f}, parsed.readFloat32("first"));
    assertArrayEquals(new float[] {3f, 4f, 5f}, parsed.readFloat32("second"));
  }

  @Test
  void testZeroLengthTensorMayPrecedeDataAtTheSameOffset(@TempDir Path dir) throws IOException {
    final String header = "{\"values\":{\"dtype\":\"F32\",\"shape\":[1],"
        + "\"data_offsets\":[0,4]},\"empty\":{\"dtype\":\"F32\",\"shape\":[0],"
        + "\"data_offsets\":[0,0]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, floatsToLittleEndianBytes(3f));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(List.of("values", "empty"), List.copyOf(parsed.tensorNames()));
    assertArrayEquals(new float[0], parsed.readFloats("empty"));
    assertArrayEquals(new float[] {3f}, parsed.readFloats("values"));
  }

  @Test
  void testMetadataMapIsParsed(@TempDir Path dir) throws IOException {
    final byte[] data = floatsToLittleEndianBytes(1f);
    final String header = "{\"__metadata__\":{\"format\":\"pt\",\"note\":\"line\\nbreak\"},"
        + "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0," + data.length + "]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals("pt", parsed.metadata().get("format"));
    assertEquals("line\nbreak", parsed.metadata().get("note"));
    assertEquals(1, parsed.size());
  }

  @Test
  void testReadsAFileWithoutTensors(@TempDir Path dir) throws IOException {
    final Path file = writeFile(dir, MODEL_FILE_NAME, "{\"__metadata__\":null}", new byte[0]);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(0, parsed.size());
    assertEquals(Set.of(), parsed.tensorNames());
    assertEquals(Map.of(), parsed.metadata());
  }

  // The format does not require the data section to be aligned; the reference writer pads the
  // header to 8 bytes, but a reader copies the bytes and accepts any header length.
  @Test
  void testReadsADataSectionThatIsNotAligned(@TempDir Path dir) throws IOException {
    final String header = singleTensorHeader("w", "F64", "[2]", 0, 16);
    final ByteBuffer data = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
        .putDouble(0.5).putDouble(-8);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data.array());

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(7, (Long.BYTES + header.length()) % 8, "the data must start unaligned");
    assertArrayEquals(new float[] {0.5f, -8f}, parsed.readFloats("w"));
  }

  @Test
  void testReadsAScalarAndAnEmptyMatrix(@TempDir Path dir) throws IOException {
    final String header = "{\"scale\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]},"
        + "\"table\":{\"dtype\":\"F32\",\"shape\":[0,3],\"data_offsets\":[4,4]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, floatsToLittleEndianBytes(2.5f));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(1, parsed.tensorInfo("scale").elementCount());
    assertArrayEquals(new float[] {2.5f}, parsed.readFloats("scale"));
    assertEquals("table", parsed.singleMatrixTensorName());
    assertArrayEquals(new float[0], parsed.readFloats("table"));
  }

  // Tensors are decoded in chunks of 1 MiB; these span two chunks and end inside the second.
  @Test
  void testDecodesTensorsThatSpanSeveralReadChunks(@TempDir Path dir) throws IOException {
    final float[] halfs = new float[600_000];
    for (int i = 0; i < halfs.length; i++) {
      halfs[i] = i % 2048 - 1024;
    }
    final Path halfFile = dir.resolve("half.safetensors");
    SafetensorsTestFiles.write(halfFile, "F16", SafetensorsTestFiles.vector("w", halfs));

    final int[] ids = new int[200_000];
    final ByteBuffer longs = ByteBuffer.allocate(ids.length * Long.BYTES)
        .order(ByteOrder.LITTLE_ENDIAN);
    for (int i = 0; i < ids.length; i++) {
      ids[i] = ids.length - 2 * i;
      longs.putLong(ids[i]);
    }
    final Path idFile = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("mapping", "I64", "[" + ids.length + "]", 0, longs.capacity()),
        longs.array());

    assertArrayEquals(halfs, SafetensorsFile.read(halfFile).readFloats("w"));
    assertArrayEquals(ids, SafetensorsFile.read(idFile).readInts("mapping"));
  }

  @Test
  void testUnknownHeaderFieldsAreSkipped(@TempDir Path dir) throws IOException {
    final byte[] data = floatsToLittleEndianBytes(1f, 2f);
    final String header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],"
        + "\"data_offsets\":[0," + data.length + "],\"future_field\":{\"nested\":[1,2,3]}}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertArrayEquals(new float[] {1f, 2f}, parsed.readFloat32("w"));
  }

  @Test
  void testSingleMatrixTensorNameFindsTheOnly2DFloat32Tensor(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.vector("bias", new float[] {9f}),
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{1f, 2f}, {3f, 4f}}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals("embeddings", parsed.singleMatrixTensorName());
  }

  @Test
  void testSingleMatrixTensorNameRejectsAmbiguity(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.matrix("a", new float[][] {{1f, 2f}, {3f, 4f}}),
        SafetensorsTestFiles.vector("bias", new float[] {9f}),
        SafetensorsTestFiles.matrix("b", new float[][] {{5f, 6f}, {7f, 8f}}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, parsed::singleMatrixTensorName);
    assertEquals("More than one 2-D float tensor in this file; specify the name explicitly. "
        + "Candidates: [a, b]", e.getMessage());
  }

  @Test
  void testSingleMatrixTensorNameRejectsNoCandidate(@TempDir Path dir) throws IOException {
    // A 2-D integer tensor is not a float matrix.
    final String header = "{\"bias\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
        + "\"ids\":{\"dtype\":\"I32\",\"shape\":[1,1],\"data_offsets\":[4,8]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[8]);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, parsed::singleMatrixTensorName);
    assertEquals("No 2-D tensor of a type that decodes to float (F32, F16, BF16, F64, I8) in "
        + "this file. Available tensors: [bias, ids]", e.getMessage());
  }

  @Test
  void testReadFloat32RejectsWrongDtype(@TempDir Path dir) throws IOException {
    final byte[] data = new byte[Long.BYTES];
    final String header = singleTensorHeader("ids", "I64", "[1]", 0, data.length);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readFloat32("ids"));
    assertEquals("Tensor 'ids' has dtype I64, not F32", e.getMessage());
  }

  @Test
  void testTensorInfoRejectsANullOrUnknownName(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file, SafetensorsTestFiles.vector("w", new float[] {1f}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals("name must not be null", assertThrows(IllegalArgumentException.class,
        () -> parsed.tensorInfo(null)).getMessage());
    assertEquals("No tensor named 'missing' in this file; available: [w]",
        assertThrows(IllegalArgumentException.class,
            () -> parsed.readFloats("missing")).getMessage());
  }

  @Test
  void testRejectsANullFile() {
    assertEquals("file must not be null", assertThrows(IllegalArgumentException.class,
        () -> SafetensorsFile.read(null)).getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"absent.safetensors", "."})
  void testRejectsAPathThatIsNotARegularFile(String name, @TempDir Path dir) {
    final Path file = dir.resolve(name);

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> SafetensorsFile.read(file));

    assertEquals("File does not exist or is not a regular file: " + file, e.getMessage());
  }

  /** {@return an 8-byte little-endian header length followed by {@code rest}} */
  private static byte[] lengthPrefixed(long headerLength, int... rest) {
    final ByteBuffer bytes = ByteBuffer.allocate(Long.BYTES + rest.length)
        .order(ByteOrder.LITTLE_ENDIAN).putLong(headerLength);
    for (final int b : rest) {
      bytes.put((byte) b);
    }
    return bytes.array();
  }

  /**
   * {@return each file that is malformed before its header is parsed, with the error after the
   * file name; JUnit requires the source to be static}
   */
  static Stream<Arguments> malformedPrefixes() {
    final String invalidUtf8 = "does not contain a valid UTF-8 header";
    return Stream.of(
        Arguments.of(new byte[0], "is too short to be a safetensors file: 0 bytes"),
        Arguments.of(new byte[] {1, 2, 3}, "is too short to be a safetensors file: 3 bytes"),
        Arguments.of(lengthPrefixed(-1), "declares a negative header length: -1"),
        Arguments.of(lengthPrefixed(Long.MIN_VALUE),
            "declares a negative header length: -9223372036854775808"),
        Arguments.of(lengthPrefixed(100_000_001), "declares a header length of 100000001 "
            + "bytes, which exceeds the safetensors limit of 100000000 bytes"),
        Arguments.of(lengthPrefixed(1000),
            "declares a header length of 1000, which does not fit in a file of 8 bytes"),
        Arguments.of(lengthPrefixed(3, '{', '}'),
            "declares a header length of 3, which does not fit in a file of 10 bytes"),
        // A truncated sequence, an encoded surrogate, and an overlong encoding of '/'.
        Arguments.of(lengthPrefixed(2, 0xC3, '('), invalidUtf8),
        Arguments.of(lengthPrefixed(3, 0xED, 0xA0, 0x80), invalidUtf8),
        Arguments.of(lengthPrefixed(2, 0xC0, 0xAF), invalidUtf8));
  }

  @ParameterizedTest
  @MethodSource("malformedPrefixes")
  void testRejectsAMalformedLengthPrefixOrHeaderEncoding(byte[] content, String error,
                                                         @TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    Files.write(file, content);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));

    assertEquals("File " + file + " " + error, e.getMessage());
  }

  /**
   * {@return each header whose tensors do not lay out the data section, with the size of that
   * section and the error after the file name; JUnit requires the source to be static}
   */
  static Stream<Arguments> malformedLayouts() {
    final String one = "{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":";
    final String contiguous = "; tensor ranges must be contiguous and non-overlapping";
    return Stream.of(
        Arguments.of("{\"w\":" + one + "[0,4]},\"w\":" + one + "[0,4]}}", 4,
            "declares tensor 'w' more than once"),
        // The parser decodes the escape first, so this is the same name twice.
        Arguments.of("{\"w\":" + one + "[0,4]},\"\\" + "u0077\":" + one + "[4,8]}}", 8,
            "declares tensor 'w' more than once"),
        Arguments.of("{\"w\":" + one + "[0,999]}}", 4,
            "tensor 'w' has a data range [0, 999) that does not fit in the file"),
        Arguments.of("{\"w\":" + one + "[4,8]}}", 8,
            "tensor 'w' begins at data offset 4 instead of 0" + contiguous),
        Arguments.of("{\"first\":" + one + "[0,4]},\"second\":" + one + "[0,4]}}", 4,
            "tensor 'second' begins at data offset 0 instead of 4" + contiguous),
        Arguments.of("{\"first\":" + one + "[0,4]},\"second\":" + one + "[8,12]}}", 12,
            "tensor 'second' begins at data offset 8 instead of 4" + contiguous),
        Arguments.of("{\"values\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
                + "\"empty\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[4,4]}}", 8,
            "tensor 'empty' begins at data offset 4 instead of 8" + contiguous),
        Arguments.of("{\"w\":" + one + "[0,4]}}", 8,
            "declares 4 bytes of tensor data but its data section has 8 bytes"),
        Arguments.of("{}", 4, "declares 0 bytes of tensor data but its data section has 4 bytes"));
  }

  @ParameterizedTest
  @MethodSource("malformedLayouts")
  void testRejectsTensorsThatDoNotLayOutTheDataSection(String header, int dataBytes,
                                                       String error, @TempDir Path dir)
      throws IOException {
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[dataBytes]);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));

    assertEquals("File " + file + " " + error, e.getMessage());
  }

  @Test
  void testNamesTheFileInAHeaderSyntaxError(@TempDir Path dir) throws IOException {
    final String header = "{\"w\":{\"dtype\":\"F32";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[0]);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));

    assertEquals("Malformed safetensors header of " + file + " at offset 18: Unterminated string",
        e.getMessage());
  }

  @Test
  void testArrayLengthRejectsATensorLargerThanAJavaArray() {
    // 2_000_000 * 2_000 = 4 billion elements, over the float[] ceiling. A file holding them
    // would take 16 GB, so the check is called on the tensor's metadata directly.
    final TensorInfo huge = new TensorInfo("w", "F32", new int[] {2_000_000, 2_000}, 0,
        16_000_000_000L);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.arrayLength(huge));

    assertEquals("Tensor 'w' declares 4000000000 elements, more than a Java array can hold "
        + "(2147483639); decoding to an array is capped there", e.getMessage());
  }

  @Test
  void testRejectsAFileTruncatedAfterRead(@TempDir Path dir) throws IOException {
    // Tensor data is streamed on demand rather than held in memory, so a file that shrinks
    // between read() and readFloat32() must be rejected rather than return partial data.
    final byte[] data = floatsToLittleEndianBytes(1f, 2f);
    final String header = singleTensorHeader("w", "F32", "[2]", 0, data.length);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    writeFile(dir, MODEL_FILE_NAME, header, floatsToLittleEndianBytes(1f));

    final EOFException e = assertThrows(EOFException.class, () -> parsed.readFloat32("w"));
    assertEquals("File " + file + " ended at byte " + Files.size(file)
        + "; it has been truncated since its header was read", e.getMessage());
  }

  // The reference reader checks every tensor's byte count against its dtype and shape when it
  // opens the file, for the types it does not decode as well.
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "F32;[2];4;8",
      "F16;[3];4;6",
      "BF16;[2, 2];10;8",
      "F64;[1];4;8",
      "I8;[2, 2];3;4",
      "I32;[1];8;4",
      "I64;[];4;8",
      "U8;[5];4;5",
      "BOOL;[3];4;3",
      "U16;[2];2;4",
      "U32;[1];2;4",
      "U64;[1];4;8",
      "C64;[1];4;8",
      "F8_E4M3;[2];1;2",
      "F4;[4];1;2",
      "F6_E2M3;[4];4;3",
      "F16;[0, 5];2;0"
  })
  void testReadRejectsAByteRangeThatDisagreesWithTheShape(String dtype, String shape,
                                                          int dataBytes, int neededBytes,
                                                          @TempDir Path dir) throws IOException {
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", dtype, shape, 0, dataBytes), new byte[dataBytes]);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));

    assertEquals("File " + file + " tensor 'w' needs " + neededBytes + " bytes for shape "
        + shape + " of " + dtype + " but its data range [0, " + dataBytes
        + ") holds " + dataBytes + " bytes", e.getMessage());
  }

  @Test
  void testReadRejectsSubByteElementsThatDoNotFillWholeBytes(@TempDir Path dir)
      throws IOException {
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", "F4", "[3]", 0, 2), new byte[2]);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));

    assertEquals("File " + file + " tensor 'w' has shape [3] of F4, which does not fill a "
        + "whole number of bytes", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"F32", "UNKNOWN"})
  void testReadRejectsAShapeWhoseSizeOverflowsALong(String dtype, @TempDir Path dir)
      throws IOException {
    final String shape = "[2147483647,2147483647,2147483647]";
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("huge", dtype, shape, 0, 0), new byte[0]);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));

    assertEquals("File " + file + " tensor 'huge' declares a shape [2147483647, 2147483647, "
        + "2147483647] whose size overflows a long", e.getMessage());
  }

  // Packed sub-byte types and dtypes newer than this reader are listed; only the dtypes the
  // reader knows the width of get the byte count check.
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {"F4;[4];2", "F6_E3M2;[4];3", "X9;[2];5"})
  void testReadListsTensorsItDoesNotDecode(String dtype, String shape, int dataBytes,
                                           @TempDir Path dir) throws IOException {
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", dtype, shape, 0, dataBytes), new byte[dataBytes]);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals(dtype, parsed.tensorInfo("w").dtype());
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readFloats("w"));
    assertEquals("Tensor 'w' has dtype " + dtype + ", not a type that decodes to float "
        + "(F32, F16, BF16, F64, I8)", e.getMessage());
  }

  @Test
  void testTensorInfoShapeIsDefensivelyCopied() {
    final int[] shape = {2, 3};
    final TensorInfo info = new TensorInfo("t", "F32", shape, 0, 24);
    shape[0] = 99;
    assertEquals(2, info.shape()[0], "construction must copy the caller's array");
    info.shape()[0] = 99;
    assertEquals(2, info.shape()[0], "the accessor must return a copy");
    assertEquals(6, info.elementCount());
  }

  @Test
  void testTensorInfoEqualsByValue() {
    final TensorInfo a = new TensorInfo("t", "F32", new int[] {2, 3}, 0, 24);
    final TensorInfo b = new TensorInfo("t", "F32", new int[] {2, 3}, 0, 24);
    assertEquals(a, b);
    assertEquals(a.hashCode(), b.hashCode());
  }

  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "-1;0;0;shape[0] must not be negative",
      "1;-1;0;dataOffsetBegin must not be negative",
      "1;2;1;dataOffsetEnd must not be less than dataOffsetBegin"
  })
  void testTensorInfoRejectsInvalidDimensionsAndOffsets(int dimension, long begin, long end,
                                                        String message) {
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> new TensorInfo("t", "F32", new int[] {dimension}, begin, end));

    assertEquals(message, error.getMessage());
  }

  @Test
  void testTensorInfoRejectsNullComponents() {
    assertEquals("name must not be null", assertThrows(IllegalArgumentException.class,
        () -> new TensorInfo(null, "F32", new int[0], 0, 4)).getMessage());
    assertEquals("dtype must not be null", assertThrows(IllegalArgumentException.class,
        () -> new TensorInfo("t", null, new int[0], 0, 4)).getMessage());
    assertEquals("shape must not be null", assertThrows(IllegalArgumentException.class,
        () -> new TensorInfo("t", "F32", null, 0, 4)).getMessage());
  }

  @Test
  void testTensorInfoRejectsElementCountOverflow() {
    final TensorInfo crafted = new TensorInfo("t", "F32",
        new int[] {Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE}, 0, 8);
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, crafted::elementCount);
    assertEquals("Tensor 't' declares a shape [2147483647, 2147483647, 2147483647] whose element "
        + "count overflows a long", e.getMessage());
  }

  // F16 is Model2Vec's default output dtype, so widening is the common downloaded-model case;
  // BF16 takes the same path with a different bit layout.
  @ParameterizedTest
  @ValueSource(strings = {"F16", "BF16"})
  void testReads16BitTensorWidenedToFloat(String dtype, @TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    final float[] expected = {1.0f, -2.0f, 0.5f, 3.5f}; // exact in both 16-bit formats
    SafetensorsTestFiles.write(file, dtype, SafetensorsTestFiles.vector("w", expected));

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    assertEquals(dtype, parsed.tensorInfo("w").dtype());
    assertArrayEquals(expected, parsed.readFloats("w"));
  }

  /**
   * {@return 16-bit patterns of each dtype and the floats they widen to: the infinities, a NaN,
   * the smallest subnormal, negative zero, the largest finite value and one; JUnit requires the
   * source to be static}
   */
  static Stream<Arguments> special16BitValues() {
    return Stream.of(
        Arguments.of("F16", new short[] {0x7C00, (short) 0xFC00, 0x7E00, 0x0001,
            (short) 0x8000, 0x7BFF, 0x3C00},
            new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, 0x1p-24f,
                -0.0f, 65504f, 1f}),
        Arguments.of("BF16", new short[] {0x7F80, (short) 0xFF80, 0x7FC0, 0x0001,
            (short) 0x8000, 0x7F7F, 0x3F80},
            new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, 0x1p-133f,
                -0.0f, 0x1.FEp127f, 1f}));
  }

  @ParameterizedTest
  @MethodSource("special16BitValues")
  void testWidensSpecial16BitValues(String dtype, short[] bits, float[] expected,
                                    @TempDir Path dir) throws IOException {
    final ByteBuffer data = ByteBuffer.allocate(bits.length * Short.BYTES)
        .order(ByteOrder.LITTLE_ENDIAN);
    for (final short value : bits) {
      data.putShort(value);
    }
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", dtype, "[" + bits.length + "]", 0, data.capacity()),
        data.array());

    // assertArrayEquals compares float bits, so NaN matches NaN and -0.0 does not match 0.0.
    assertArrayEquals(expected, SafetensorsFile.read(file).readFloats("w"));
  }

  @Test
  void testSingleMatrixTensorNameAcceptsF16(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file, "F16",
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{1f, 2f}, {3f, 4f}}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    assertEquals("embeddings", parsed.singleMatrixTensorName());
  }

  @Test
  void testReadFloat32StrictlyRejectsF16(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file, "F16", SafetensorsTestFiles.vector("w", new float[] {1f, 2f}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    // readFloats accepts it; the strict readFloat32 must not.
    assertArrayEquals(new float[] {1f, 2f}, parsed.readFloats("w"));
    assertEquals("Tensor 'w' has dtype F16, not F32", assertThrows(InvalidFormatException.class,
        () -> parsed.readFloat32("w")).getMessage());
  }

  // Model2Vec saves tables as float64 or int8 as well (its quantize step). An int8 table holds
  // the rounded values without their scale, and the vectors are compared by direction, so the
  // reader widens the raw values.
  @Test
  void testReadsF64TensorNarrowedToFloat(@TempDir Path dir) throws IOException {
    final double[] values = {1.5, -0.25, 1e300, -1e300, Double.NaN, -0.0, Double.MIN_VALUE,
        0x1p-149};
    final ByteBuffer data = ByteBuffer.allocate(values.length * Double.BYTES)
        .order(ByteOrder.LITTLE_ENDIAN);
    for (final double value : values) {
      data.putDouble(value);
    }
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", "F64", "[" + values.length + "]", 0, data.capacity()),
        data.array());

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    // Out of the float range, a value rounds to an infinity or to zero, keeping its sign.
    assertArrayEquals(new float[] {1.5f, -0.25f, Float.POSITIVE_INFINITY,
        Float.NEGATIVE_INFINITY, Float.NaN, -0.0f, 0f, Float.MIN_VALUE}, parsed.readFloats("w"));
  }

  @Test
  void testReadsI8TensorWidenedToFloat(@TempDir Path dir) throws IOException {
    final byte[] data = {1, -2, 127, -128};
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("embeddings", "I8", "[2,2]", 0, data.length), data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertEquals("embeddings", parsed.singleMatrixTensorName());
    assertArrayEquals(new float[] {1f, -2f, 127f, -128f}, parsed.readFloats("embeddings"));
  }

  @Test
  void testReadFloatsRejectsAnIntegerTypeOtherThanI8(@TempDir Path dir) throws IOException {
    final byte[] data = new byte[8];
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", "I64", "[1]", 0, data.length), data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readFloats("w"));
    assertEquals("Tensor 'w' has dtype I64, not a type that decodes to float "
        + "(F32, F16, BF16, F64, I8)", e.getMessage());
  }

  // A quantized Model2Vec table maps token ids to table rows through an integer tensor.
  @ParameterizedTest
  @ValueSource(strings = {"I32", "I64"})
  void testReadsIntegerTensorAsInts(String dtype, @TempDir Path dir) throws IOException {
    final int width = "I32".equals(dtype) ? Integer.BYTES : Long.BYTES;
    final int[] values = {0, 7, -1, Integer.MIN_VALUE, Integer.MAX_VALUE};
    final ByteBuffer data = ByteBuffer.allocate(values.length * width)
        .order(ByteOrder.LITTLE_ENDIAN);
    for (final int value : values) {
      if (width == Integer.BYTES) {
        data.putInt(value);
      } else {
        data.putLong(value);
      }
    }
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("mapping", dtype, "[5]", 0, data.capacity()), data.array());

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertArrayEquals(new int[] {0, 7, -1, Integer.MIN_VALUE, Integer.MAX_VALUE},
        parsed.readInts("mapping"));
  }

  @ParameterizedTest
  @ValueSource(longs = {2147483648L, -2147483649L})
  void testReadIntsRejectsI64ValuesOutsideTheIntRange(long value, @TempDir Path dir)
      throws IOException {
    final ByteBuffer data = ByteBuffer.allocate(2 * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    data.putLong(1).putLong(value);
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("mapping", "I64", "[2]", 0, data.capacity()), data.array());

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readInts("mapping"));
    assertEquals("Tensor 'mapping' holds " + value + " at index 1, outside the int range",
        e.getMessage());
  }

  @Test
  void testReadIntsRejectsAFloatTensor(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file, SafetensorsTestFiles.vector("w", new float[] {1f}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readInts("w"));
    assertEquals("Tensor 'w' has dtype F32, not a type that decodes to int (I32, I64)",
        e.getMessage());
  }
}
