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

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.ShortBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.java.Experimental;

/**
 * Reads a <a href="https://github.com/huggingface/safetensors">safetensors</a> file: an 8-byte
 * little-endian header length, a JSON header describing each tensor's dtype, shape, and byte
 * range, followed by the raw tensor bytes. {@link #readFloats(String)} decodes the {@code F32},
 * {@code F16} (IEEE half), {@code BF16} (bfloat16), {@code F64} and {@code I8} dtypes to
 * {@code float}, and {@link #readInts(String)} decodes {@code I32} and {@code I64} to
 * {@code int}. A tensor of another dtype is listed but not decoded.
 *
 * <p>{@link #read(Path)} validates the whole layout the way the reference reader does: the
 * header length and encoding, the header's JSON structure, unique tensor names, byte ranges that
 * cover the data section without gaps or overlaps, and, for every dtype the format defines, a
 * byte range that holds exactly the bytes the tensor's shape needs. The header may be padded
 * with trailing spaces, unknown fields of a tensor record are skipped, and the data section
 * does not have to be aligned.</p>
 *
 * <p>Only the header is read eagerly; tensor data is streamed into a fresh array with positional
 * reads on request, so a decoded array is capped at {@link Integer#MAX_VALUE} - 8 elements.
 * The file must stay in place and unchanged between {@link #read(Path)} and a later decode. A
 * file truncated between those operations is rejected.</p>
 *
 * <p>Instances are immutable and safe for concurrent use: every decode opens its own channel and
 * fills a fresh array the caller owns.</p>
 *
 * <p>Warning: Experimental new feature; the API might change in a later release.</p>
 *
 * @since 3.0.0
 */
@Experimental
@ThreadSafe
public final class SafetensorsFile {

  private static final int HEADER_LENGTH_PREFIX_BYTES = 8;

  private static final long MAX_HEADER_SIZE = 100_000_000L;

  /** The header's dtype marker for 32-bit IEEE floats. */
  private static final String DTYPE_F32 = "F32";

  /** The header's dtype marker for 16-bit IEEE half floats. */
  private static final String DTYPE_F16 = "F16";

  /** The header's dtype marker for 16-bit bfloat16 floats. */
  private static final String DTYPE_BF16 = "BF16";

  /** The header's dtype marker for 64-bit IEEE floats. */
  private static final String DTYPE_F64 = "F64";

  /** The header's dtype marker for signed 8-bit integers. */
  private static final String DTYPE_I8 = "I8";

  /** The header's dtype marker for signed 32-bit integers. */
  private static final String DTYPE_I32 = "I32";

  /** The header's dtype marker for signed 64-bit integers. */
  private static final String DTYPE_I64 = "I64";

  /** What {@link #dtypeBits(String)} returns for a dtype this reader does not know. */
  private static final int UNKNOWN_DTYPE_BITS = 0;

  /** The dtypes {@link #readFloats(String)} decodes, as listed in its error messages. */
  private static final String FLOAT_DTYPES = String.join(", ",
      DTYPE_F32, DTYPE_F16, DTYPE_BF16, DTYPE_F64, DTYPE_I8);

  // Positional-read chunk size, a multiple of every element width so each filled chunk decodes
  // to whole elements.
  private static final int READ_CHUNK_BYTES = 1 << 20;

  // Array allocation limits are slightly below Integer.MAX_VALUE and vary by JVM; 8 is the
  // commonly reserved headroom.
  private static final long MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;

  private final Path file;
  private final long dataStart;
  private final Map<String, TensorInfo> tensorsByName;
  private final Map<String, String> metadata;

  /** Holds the parsed header; built by {@link #read(Path)}. */
  private SafetensorsFile(Path file, long dataStart, Map<String, TensorInfo> tensorsByName,
                           Map<String, String> metadata) {
    this.file = file;
    this.dataStart = dataStart;
    this.tensorsByName = tensorsByName;
    this.metadata = metadata;
  }

  /**
   * Reads a safetensors file's header.
   *
   * @param file The file to read. Must not be {@code null} and must exist.
   * @return The parsed file, with every tensor's metadata resolved and validated against the
   *     file's actual length.
   * @throws IllegalArgumentException Thrown if {@code file} is {@code null} or missing.
   * @throws InvalidFormatException Thrown if the file is malformed, including a tensor whose
   *     byte range holds a different number of bytes than its dtype and shape need.
   * @throws IOException Thrown if reading the file fails.
   */
  public static SafetensorsFile read(Path file) throws IOException {
    ParamChecks.requireNonNullArg(file, "file");
    if (!Files.isRegularFile(file)) {
      throw new IllegalArgumentException("File does not exist or is not a regular file: " + file);
    }
    try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
      final long fileSize = channel.size();
      if (fileSize < HEADER_LENGTH_PREFIX_BYTES) {
        throw new InvalidFormatException(
            "File " + file + " is too short to be a safetensors file: " + fileSize + " bytes");
      }
      final ByteBuffer prefix = ByteBuffer.allocate(HEADER_LENGTH_PREFIX_BYTES)
          .order(ByteOrder.LITTLE_ENDIAN);
      readFully(channel, prefix, 0, file);
      final long headerLength = prefix.flip().getLong();
      if (headerLength < 0) {
        throw new InvalidFormatException(
            "File " + file + " declares a negative header length: " + headerLength);
      }
      if (headerLength > MAX_HEADER_SIZE) {
        throw new InvalidFormatException("File " + file + " declares a header length of "
            + headerLength + " bytes, which exceeds the safetensors limit of "
            + MAX_HEADER_SIZE + " bytes");
      }
      if (headerLength > fileSize - HEADER_LENGTH_PREFIX_BYTES) {
        throw new InvalidFormatException("File " + file + " declares a header length of "
            + headerLength + ", which does not fit in a file of " + fileSize + " bytes");
      }
      final ByteBuffer headerBytes = ByteBuffer.allocate((int) headerLength);
      readFully(channel, headerBytes, HEADER_LENGTH_PREFIX_BYTES, file);
      final String headerJson;
      try {
        headerJson = StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(headerBytes.flip()).toString();
      } catch (CharacterCodingException e) {
        throw new InvalidFormatException(
            "File " + file + " does not contain a valid UTF-8 header", e);
      }
      final SafetensorsHeaderParser.Result parsed = SafetensorsHeaderParser.parse(headerJson, file);
      final long dataStart = HEADER_LENGTH_PREFIX_BYTES + headerLength;
      final long dataLength = fileSize - dataStart;
      final Map<String, TensorInfo> tensorsByName =
          new LinkedHashMap<>(parsed.tensors().size() * 2);
      for (final TensorInfo tensor : parsed.tensors()) {
        if (tensor.dataOffsetBegin() < 0 || tensor.dataOffsetEnd() < tensor.dataOffsetBegin()
            || tensor.dataOffsetEnd() > dataLength) {
          throw new InvalidFormatException("File " + file + " tensor '" + tensor.name()
              + "' has a data range [" + tensor.dataOffsetBegin() + ", " + tensor.dataOffsetEnd()
              + ") that does not fit in the file");
        }
        if (tensorsByName.putIfAbsent(tensor.name(), tensor) != null) {
          throw new InvalidFormatException(
              "File " + file + " declares tensor '" + tensor.name() + "' more than once");
        }
        requireShapeMatchesRange(tensor, file);
      }
      final List<TensorInfo> tensorsByOffset = new ArrayList<>(parsed.tensors());
      tensorsByOffset.sort(Comparator.comparingLong(TensorInfo::dataOffsetBegin)
          .thenComparingLong(TensorInfo::dataOffsetEnd));
      long expectedOffset = 0;
      for (final TensorInfo tensor : tensorsByOffset) {
        if (tensor.dataOffsetBegin() != expectedOffset) {
          throw new InvalidFormatException("File " + file + " tensor '" + tensor.name()
              + "' begins at data offset " + tensor.dataOffsetBegin() + " instead of "
              + expectedOffset + "; tensor ranges must be contiguous and non-overlapping");
        }
        expectedOffset = tensor.dataOffsetEnd();
      }
      if (expectedOffset != dataLength) {
        throw new InvalidFormatException("File " + file + " declares " + expectedOffset
            + " bytes of tensor data but its data section has " + dataLength + " bytes");
      }
      return new SafetensorsFile(file, dataStart, Collections.unmodifiableMap(tensorsByName),
          Collections.unmodifiableMap(parsed.metadata()));
    }
  }

  /**
   * Checks a tensor's shape against its byte range the way the reference reader does: the size
   * of the shape must fit a {@code long}, and for a dtype of known width the range must hold
   * exactly the bytes the shape needs. A dtype this reader does not know is listed with the
   * range its header gives.
   *
   * @param tensor The tensor, whose range already fits in the data section.
   * @param file   The file, for error messages.
   * @throws InvalidFormatException Thrown if the size of the shape overflows a {@code long}, its
   *     elements do not fill a whole number of bytes, or its range holds a different number of
   *     bytes.
   */
  private static void requireShapeMatchesRange(TensorInfo tensor, Path file)
      throws InvalidFormatException {
    final int[] shape = tensor.shape();
    final int elementBits = dtypeBits(tensor.dtype());
    // Like the reference reader, bound the non-zero dimensions even when a zero dimension makes
    // the tensor empty, since a consumer derives strides from them.
    long size = elementBits == UNKNOWN_DTYPE_BITS ? 1 : elementBits;
    boolean empty = false;
    for (final int dimension : shape) {
      if (dimension == 0) {
        empty = true;
      } else {
        try {
          size = Math.multiplyExact(size, dimension);
        } catch (ArithmeticException e) {
          throw new InvalidFormatException("File " + file + " tensor '" + tensor.name()
              + "' declares a shape " + Arrays.toString(shape) + " whose size overflows a long",
              e);
        }
      }
    }
    if (elementBits == UNKNOWN_DTYPE_BITS) {
      return;
    }
    final long bits = empty ? 0 : size;
    if (bits % Byte.SIZE != 0) {
      throw new InvalidFormatException("File " + file + " tensor '" + tensor.name()
          + "' has shape " + Arrays.toString(shape) + " of " + tensor.dtype()
          + ", which does not fill a whole number of bytes");
    }
    final long neededBytes = bits / Byte.SIZE;
    final long rangeBytes = tensor.dataOffsetEnd() - tensor.dataOffsetBegin();
    if (neededBytes != rangeBytes) {
      throw new InvalidFormatException("File " + file + " tensor '" + tensor.name() + "' needs "
          + neededBytes + " bytes for shape " + Arrays.toString(shape) + " of " + tensor.dtype()
          + " but its data range [" + tensor.dataOffsetBegin() + ", " + tensor.dataOffsetEnd()
          + ") holds " + rangeBytes + " bytes");
    }
  }

  /**
   * {@return the bits one element of {@code dtype} occupies, as the safetensors format defines
   * them, or {@link #UNKNOWN_DTYPE_BITS} for a dtype this reader does not know}
   *
   * @param dtype The dtype as the header writes it.
   */
  private static int dtypeBits(String dtype) {
    return switch (dtype) {
      case "F4" -> 4;
      case "F6_E2M3", "F6_E3M2" -> 6;
      case "BOOL", "U8", DTYPE_I8, "F8_E5M2", "F8_E4M3", "F8_E8M0", "F8_E4M3FNUZ",
           "F8_E5M2FNUZ" -> Byte.SIZE;
      case "I16", "U16", DTYPE_F16, DTYPE_BF16 -> Short.SIZE;
      case DTYPE_I32, "U32", DTYPE_F32 -> Integer.SIZE;
      case DTYPE_I64, "U64", DTYPE_F64, "C64" -> Long.SIZE;
      default -> UNKNOWN_DTYPE_BITS;
    };
  }

  /**
   * {@return the names of every tensor declared in the header, in header order, as a set that
   * cannot be modified}
   */
  public Set<String> tensorNames() {
    return tensorsByName.keySet();
  }

  /**
   * Returns the header metadata for one tensor.
   *
   * @param name The tensor's name. Must not be {@code null}.
   * @return The tensor's metadata.
   * @throws IllegalArgumentException Thrown if {@code name} is {@code null} or not a tensor in
   *     this file.
   */
  public TensorInfo tensorInfo(String name) {
    ParamChecks.requireNonNullArg(name, "name");
    final TensorInfo info = tensorsByName.get(name);
    if (info == null) {
      throw new IllegalArgumentException(
          "No tensor named '" + name + "' in this file; available: " + tensorsByName.keySet());
    }
    return info;
  }

  /**
   * Decodes a tensor's data to {@code float[]}, streaming it from the file. Accepts the
   * {@code F32}, {@code F16} (IEEE half), {@code BF16} (bfloat16), {@code F64} and {@code I8}
   * dtypes. The 16-bit types and {@code I8} are widened to {@code float}; {@code F64} is
   * narrowed with Java's rounding, so a value beyond the {@code float} range becomes an
   * infinity. {@code F16} is Model2Vec's default output dtype, so this is the common case for
   * downloaded distilled tables; Model2Vec writes {@code F64} and {@code I8} tables as well, the
   * latter without a scale, so its values are the rounded integers.
   *
   * @param name The tensor's name. Must not be {@code null}.
   * @return The tensor's elements in row-major (shape outermost-first) order.
   * @throws IllegalArgumentException Thrown if {@code name} is {@code null} or not a tensor in
   *     this file.
   * @throws InvalidFormatException Thrown if the tensor has none of the dtypes above or is
   *     larger than a Java array can hold.
   * @throws EOFException Thrown if the file has been truncated since {@link #read(Path)}
   *     validated the tensor's byte range.
   * @throws IOException Thrown if reading the file fails.
   */
  public float[] readFloats(String name) throws IOException {
    final TensorInfo info = tensorInfo(name);
    final int elementBytes = floatElementBytes(info.dtype(), name);
    final float[] values = new float[arrayLength(info)];
    final long byteLength = info.dataOffsetEnd() - info.dataOffsetBegin();
    final String dtype = info.dtype();
    try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
      final ByteBuffer chunk = ByteBuffer.allocate((int) Math.min(READ_CHUNK_BYTES, byteLength))
          .order(ByteOrder.LITTLE_ENDIAN);
      long position = dataStart + info.dataOffsetBegin();
      int decoded = 0;
      while (decoded < values.length) {
        chunk.clear();
        final long remainingBytes = byteLength - (long) decoded * elementBytes;
        if (remainingBytes < chunk.capacity()) {
          chunk.limit((int) remainingBytes);
        }
        readFully(channel, chunk, position, file);
        chunk.flip();
        final int count = chunk.remaining() / elementBytes;
        decodeInto(chunk, dtype, values, decoded, count);
        decoded += count;
        position += (long) count * elementBytes;
      }
      return values;
    }
  }

  /**
   * Decodes an integer tensor's data to {@code int[]}, such as the {@code mapping} tensor that
   * points a quantized Model2Vec table's token ids at its rows. Accepts the {@code I32} and
   * {@code I64} dtypes.
   *
   * @param name The tensor's name. Must not be {@code null}.
   * @return The tensor's elements in row-major (shape outermost-first) order.
   * @throws IllegalArgumentException Thrown if {@code name} is {@code null} or not a tensor in
   *     this file.
   * @throws InvalidFormatException Thrown if the tensor is neither {@code I32} nor {@code I64},
   *     holds a value outside the {@code int} range, or is larger than a Java array can hold.
   * @throws EOFException Thrown if the file has been truncated since {@link #read(Path)}
   *     validated the tensor's byte range.
   * @throws IOException Thrown if reading the file fails.
   */
  public int[] readInts(String name) throws IOException {
    final TensorInfo info = tensorInfo(name);
    final String dtype = info.dtype();
    final int elementBytes = switch (dtype) {
      case DTYPE_I32 -> Integer.BYTES;
      case DTYPE_I64 -> Long.BYTES;
      default -> throw new InvalidFormatException("Tensor '" + name + "' has dtype " + dtype
          + ", not a type that decodes to int (" + DTYPE_I32 + ", " + DTYPE_I64 + ")");
    };
    final int[] values = new int[arrayLength(info)];
    final long byteLength = info.dataOffsetEnd() - info.dataOffsetBegin();
    try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
      final ByteBuffer chunk = ByteBuffer.allocate((int) Math.min(READ_CHUNK_BYTES, byteLength))
          .order(ByteOrder.LITTLE_ENDIAN);
      long position = dataStart + info.dataOffsetBegin();
      int decoded = 0;
      while (decoded < values.length) {
        chunk.clear();
        final long remainingBytes = byteLength - (long) decoded * elementBytes;
        if (remainingBytes < chunk.capacity()) {
          chunk.limit((int) remainingBytes);
        }
        readFully(channel, chunk, position, file);
        chunk.flip();
        final int count = chunk.remaining() / elementBytes;
        for (int i = 0; i < count; i++) {
          final long value = elementBytes == Integer.BYTES ? chunk.getInt() : chunk.getLong();
          if (value < Integer.MIN_VALUE || value > Integer.MAX_VALUE) {
            throw new InvalidFormatException("Tensor '" + name + "' holds " + value
                + " at index " + (decoded + i) + ", outside the int range");
          }
          values[decoded + i] = (int) value;
        }
        decoded += count;
        position += (long) count * elementBytes;
      }
      return values;
    }
  }

  /**
   * {@return the tensor's element count as the length of the array it decodes into}
   *
   * <p>{@link #read(Path)} has checked the count against the tensor's byte range, so only the
   * Java array limit is left to check.</p>
   *
   * @param info The tensor to decode.
   * @throws InvalidFormatException Thrown if the element count exceeds what a Java array can
   *     hold.
   */
  static int arrayLength(TensorInfo info) throws InvalidFormatException {
    final long elementCount = info.elementCount();
    if (elementCount > MAX_ARRAY_LENGTH) {
      throw new InvalidFormatException("Tensor '" + info.name() + "' declares " + elementCount
          + " elements, more than a Java array can hold (" + MAX_ARRAY_LENGTH
          + "); decoding to an array is capped there");
    }
    return (int) elementCount;
  }

  /**
   * Decodes an {@code F32} tensor, rejecting any other dtype. Use {@link #readFloats(String)} to
   * also accept the other dtypes that decode to {@code float}.
   *
   * @param name The tensor's name. Must not be {@code null}.
   * @return The tensor's elements in row-major (shape outermost-first) order.
   * @throws IllegalArgumentException Thrown if {@code name} is {@code null} or not a tensor in
   *     this file.
   * @throws InvalidFormatException Thrown if the tensor is not declared with dtype {@code F32}
   *     or is larger than a Java array can hold.
   * @throws EOFException Thrown if the file has been truncated since {@link #read(Path)}.
   * @throws IOException Thrown if reading the file fails.
   */
  float[] readFloat32(String name) throws IOException {
    final TensorInfo info = tensorInfo(name);
    if (!DTYPE_F32.equals(info.dtype())) {
      throw new InvalidFormatException(
          "Tensor '" + name + "' has dtype " + info.dtype() + ", not " + DTYPE_F32);
    }
    return readFloats(name);
  }

  /**
   * Converts one chunk of raw tensor bytes into the output array according to its dtype.
   *
   * @param chunk  The raw little-endian bytes, positioned at the first element to decode.
   * @param dtype  The tensor's dtype, one that {@link #floatElementBytes} accepts.
   * @param out    The destination array.
   * @param offset The index in {@code out} to write the first decoded element to.
   * @param count  The number of elements to decode from {@code chunk}.
   */
  private void decodeInto(ByteBuffer chunk, String dtype, float[] out, int offset, int count) {
    switch (dtype) {
      case DTYPE_F32 -> chunk.asFloatBuffer().get(out, offset, count);
      case DTYPE_F16 -> {
        final ShortBuffer shorts = chunk.asShortBuffer();
        for (int i = 0; i < count; i++) {
          out[offset + i] = Float.float16ToFloat(shorts.get());
        }
      }
      case DTYPE_BF16 -> {
        // bfloat16 is the high 16 bits of a float32: shift back up and reinterpret.
        final ShortBuffer shorts = chunk.asShortBuffer();
        for (int i = 0; i < count; i++) {
          out[offset + i] = Float.intBitsToFloat((shorts.get() & 0xFFFF) << 16);
        }
      }
      case DTYPE_F64 -> {
        final DoubleBuffer doubles = chunk.asDoubleBuffer();
        for (int i = 0; i < count; i++) {
          out[offset + i] = (float) doubles.get();
        }
      }
      case DTYPE_I8 -> {
        for (int i = 0; i < count; i++) {
          out[offset + i] = chunk.get();
        }
      }
      default -> throw new IllegalArgumentException("Unsupported float dtype: " + dtype);
    }
  }

  /**
   * {@return the number of bytes one element of {@code dtype} occupies}
   *
   * @param dtype      The tensor dtype.
   * @param tensorName The tensor's name, for the error message.
   * @throws InvalidFormatException Thrown if {@code dtype} does not decode to {@code float}.
   */
  private int floatElementBytes(String dtype, String tensorName)
      throws InvalidFormatException {
    return switch (dtype) {
      case DTYPE_F32 -> Float.BYTES;
      case DTYPE_F16, DTYPE_BF16 -> Short.BYTES;
      case DTYPE_F64 -> Double.BYTES;
      case DTYPE_I8 -> Byte.BYTES;
      default -> throw new InvalidFormatException("Tensor '" + tensorName + "' has dtype "
          + dtype + ", not a type that decodes to float (" + FLOAT_DTYPES + ")");
    };
  }

  /** {@return whether {@link #readFloats(String)} decodes {@code dtype}} */
  private boolean decodesToFloat(String dtype) {
    return switch (dtype) {
      case DTYPE_F32, DTYPE_F16, DTYPE_BF16, DTYPE_F64, DTYPE_I8 -> true;
      default -> false;
    };
  }

  /**
   * Fills the buffer with bytes starting at the given file position.
   *
   * @param channel  The open channel to read from.
   * @param buffer   The buffer to fill.
   * @param position The starting file position.
   * @param file     The file, for error messages.
   * @throws EOFException Thrown if the file ends before the buffer is full, which can only
   *     happen when the file shrank after {@link #read(Path)} validated its ranges.
   * @throws IOException Thrown if reading fails.
   */
  private static void readFully(FileChannel channel, ByteBuffer buffer, long position, Path file)
      throws IOException {
    while (buffer.hasRemaining()) {
      final int read = channel.read(buffer, position + buffer.position());
      if (read < 0) {
        throw new EOFException("File " + file + " ended at byte "
            + (position + buffer.position())
            + "; it has been truncated since its header was read");
      }
    }
  }

  /**
   * Finds the single 2-dimensional tensor in this file whose dtype {@link #readFloats(String)}
   * decodes, the shape a static embedding table's weight matrix takes
   * (vocabulary size by hidden dimension). It does not guess from the tensor name.
   *
   * @return The name of the single 2-D tensor that decodes to float.
   * @throws InvalidFormatException Thrown if the file has zero or more than one such
   *     tensor; the message lists every candidate so the caller can pick explicitly with
   *     {@link #readFloats(String)}.
   */
  public String singleMatrixTensorName() throws InvalidFormatException {
    final List<String> candidates = new ArrayList<>();
    for (final TensorInfo info : tensorsByName.values()) {
      if (decodesToFloat(info.dtype()) && info.shape().length == 2) {
        candidates.add(info.name());
      }
    }
    if (candidates.isEmpty()) {
      throw new InvalidFormatException(
          "No 2-D tensor of a type that decodes to float (" + FLOAT_DTYPES
              + ") in this file. Available tensors: "
              + tensorsByName.keySet());
    }
    if (candidates.size() > 1) {
      throw new InvalidFormatException(
          "More than one 2-D float tensor in this file; specify the name explicitly. "
              + "Candidates: " + candidates);
    }
    return candidates.getFirst();
  }

  /** {@return the file's {@code __metadata__} string map, empty when the header has none} */
  Map<String, String> metadata() {
    return metadata;
  }

  /** {@return the total number of tensors declared in this file} */
  public int size() {
    return tensorsByName.size();
  }
}
