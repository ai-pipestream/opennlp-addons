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
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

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
        SafetensorsTestFiles.matrix("b", new float[][] {{5f, 6f}, {7f, 8f}}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertThrows(InvalidFormatException.class, parsed::singleMatrixTensorName);
  }

  @Test
  void testSingleMatrixTensorNameRejectsNoCandidate(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve(MODEL_FILE_NAME);
    SafetensorsTestFiles.write(file, SafetensorsTestFiles.vector("bias", new float[] {1f}));

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertThrows(InvalidFormatException.class, parsed::singleMatrixTensorName);
  }

  @Test
  void testReadFloat32RejectsWrongDtype(@TempDir Path dir) throws IOException {
    final byte[] data = new byte[] {1, 2};
    final String header = singleTensorHeader("ids", "I64", "[1]", 0, 2);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readFloat32("ids"));
    assertEquals("Tensor 'ids' has dtype I64, not F32", e.getMessage());
  }

  @Test
  void testTensorInfoRejectsUnknownName(@TempDir Path dir) throws IOException {
    final byte[] data = floatsToLittleEndianBytes(1f);
    final String header = singleTensorHeader("w", "F32", "[1]", 0, 4);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertThrows(IllegalArgumentException.class, () -> parsed.tensorInfo("missing"));
  }

  @Test
  void testRejectsNullAndMissingFile(@TempDir Path dir) {
    assertThrows(IllegalArgumentException.class, () -> SafetensorsFile.read(null));
    assertThrows(IllegalArgumentException.class,
        () -> SafetensorsFile.read(dir.resolve("absent.safetensors")));
  }

  @Test
  void testRejectsFileShorterThanTheLengthPrefix(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("truncated.safetensors");
    Files.write(file, new byte[] {1, 2, 3});

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsHeaderLengthLargerThanTheFile(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("bad-length.safetensors");
    final byte[] prefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        .putLong(1000L).array();
    Files.write(file, prefix);

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsHeaderLargerThanTheSafetensorsLimit(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("oversized-header.safetensors");
    final byte[] prefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        .putLong(100_000_001L).array();
    Files.write(file, prefix);

    final InvalidFormatException exception =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
    assertTrue(exception.getMessage().contains("100000000 bytes"), exception.getMessage());
  }

  @Test
  void testRejectsDuplicateTensorName(@TempDir Path dir) throws IOException {
    // The same key twice is syntactically valid JSON (just semantically ambiguous), so the
    // header parser itself does not reject it; SafetensorsFile's post-parse check does.
    final String header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
        + "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[] {1, 2, 3, 4});

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
    assertTrue(e.getMessage().contains("more than once"));
  }

  @Test
  void testRejectsTensorMissingRequiredField(@TempDir Path dir) throws IOException {
    final String header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[0]);

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsDataOffsetsOutOfRange(@TempDir Path dir) throws IOException {
    final String header = singleTensorHeader("w", "F32", "[1]", 0, 999);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[] {1, 2, 3, 4});

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsOverlappingTensorRanges(@TempDir Path dir) throws IOException {
    final String header = "{\"first\":{\"dtype\":\"F32\",\"shape\":[1],"
        + "\"data_offsets\":[0,4]},\"second\":{\"dtype\":\"F32\",\"shape\":[1],"
        + "\"data_offsets\":[0,4]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[4]);

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsGapsBetweenTensorRanges(@TempDir Path dir) throws IOException {
    final String header = "{\"first\":{\"dtype\":\"F32\",\"shape\":[1],"
        + "\"data_offsets\":[0,4]},\"second\":{\"dtype\":\"F32\",\"shape\":[1],"
        + "\"data_offsets\":[8,12]}}";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[12]);

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsTrailingTensorData(@TempDir Path dir) throws IOException {
    final String header = singleTensorHeader("w", "F32", "[1]", 0, 4);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[8]);

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsUnterminatedString(@TempDir Path dir) throws IOException {
    final String header = "{\"w\":{\"dtype\":\"F32";
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[0]);

    assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
  }

  @Test
  void testRejectsInvalidUtf8InHeader(@TempDir Path dir) throws IOException {
    final byte[] invalidUtf8 = {(byte) 0xC3, 0x28};
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        .putLong(invalidUtf8.length).array());
    out.write(invalidUtf8);
    final Path file = dir.resolve("invalid-utf8.safetensors");
    Files.write(file, out.toByteArray());

    final InvalidFormatException exception =
        assertThrows(InvalidFormatException.class, () -> SafetensorsFile.read(file));
    assertTrue(exception.getMessage().contains("valid UTF-8"), exception.getMessage());
  }

  @Test
  void testRejectsTensorLargerThanAJavaArray(@TempDir Path dir) throws IOException {
    // 2_000_000 * 2_000 = 4 billion elements, over the float[] ceiling. The bogus small data
    // range keeps the file tiny; the array-ceiling check fires before the range-mismatch check
    // because it subsumes it for tensors this large.
    final String header = singleTensorHeader("w", "F32", "[2000000,2000]", 0, 4);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[] {1, 2, 3, 4});

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readFloat32("w"));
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

  @Test
  void testReadFloat32RejectsElementCountByteRangeMismatch(@TempDir Path dir) throws IOException {
    // Shape [2] declares two F32 elements (8 bytes) but the data range holds only one.
    final byte[] data = floatsToLittleEndianBytes(1f);
    final String header = singleTensorHeader("w", "F32", "[2]", 0, data.length);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, data);

    final SafetensorsFile parsed = SafetensorsFile.read(file);
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> parsed.readFloat32("w"));
    assertEquals("Tensor 'w' declares 2 F32 elements but its data range is 4 bytes",
        e.getMessage());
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
  @CsvSource({
      "-1, 0, 0, shape[0]",
      "1, -1, 0, dataOffsetBegin",
      "1, 2, 1, dataOffsetEnd"
  })
  void testTensorInfoRejectsInvalidDimensionsAndOffsets(int dimension, long begin, long end,
                                                        String messagePart) {
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> new TensorInfo("t", "F32", new int[] {dimension}, begin, end));

    assertTrue(error.getMessage().contains(messagePart), error.getMessage());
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

  @Test
  void testReadFloatsReportsElementCountOverflowAsInvalidFormat(@TempDir Path dir)
      throws IOException {
    final String header = singleTensorHeader("huge", "F32",
        "[2147483647,2147483647,2147483647]", 0, 0);
    final Path file = writeFile(dir, MODEL_FILE_NAME, header, new byte[0]);
    final SafetensorsFile parsed = SafetensorsFile.read(file);

    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> parsed.readFloats("huge"));

    assertEquals("Tensor 'huge' declares a shape [2147483647, 2147483647, 2147483647] whose "
        + "element count overflows a long", error.getMessage());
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
    assertArrayEquals(expected, parsed.readFloats("w"), 1e-3f);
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
    assertArrayEquals(new float[] {1f, 2f}, parsed.readFloats("w"), 1e-3f);
    assertThrows(InvalidFormatException.class, () -> parsed.readFloat32("w"));
  }

  // Model2Vec saves tables as float64 or int8 as well (its quantize step). An int8 table holds
  // the rounded values without their scale, and the vectors are compared by direction, so the
  // reader widens the raw values.
  @Test
  void testReadsF64TensorNarrowedToFloat(@TempDir Path dir) throws IOException {
    final ByteBuffer data = ByteBuffer.allocate(3 * Double.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    data.putDouble(1.5).putDouble(-0.25).putDouble(1e300);
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("w", "F64", "[3]", 0, data.capacity()), data.array());

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertArrayEquals(new float[] {1.5f, -0.25f, Float.POSITIVE_INFINITY}, parsed.readFloats("w"));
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
    final ByteBuffer data = ByteBuffer.allocate(3 * width).order(ByteOrder.LITTLE_ENDIAN);
    for (final int value : new int[] {0, 7, Integer.MAX_VALUE}) {
      if (width == Integer.BYTES) {
        data.putInt(value);
      } else {
        data.putLong(value);
      }
    }
    final Path file = writeFile(dir, MODEL_FILE_NAME,
        singleTensorHeader("mapping", dtype, "[3]", 0, data.capacity()), data.array());

    final SafetensorsFile parsed = SafetensorsFile.read(file);

    assertArrayEquals(new int[] {0, 7, Integer.MAX_VALUE}, parsed.readInts("mapping"));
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
