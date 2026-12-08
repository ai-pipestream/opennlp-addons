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
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.StringJoiner;

/**
 * Writes small well-formed safetensors fixtures for tests and benchmarks. Negative tests that
 * need malformed bytes construct those bytes directly.
 */
final class SafetensorsTestFiles {

  /** Not instantiable. */
  private SafetensorsTestFiles() {
  }

  /** One F32 tensor to write: a name, a shape, and the values in row-major order. */
  record Tensor(String name, int[] shape, float[] values) {
  }

  /**
   * {@return a tensor of the given 2-D matrix, row-major}
   *
   * @param name The tensor name.
   * @param rows The matrix rows, each of the same length.
   */
  static Tensor matrix(String name, float[][] rows) {
    final int dimension = rows[0].length;
    final float[] values = new float[rows.length * dimension];
    for (int r = 0; r < rows.length; r++) {
      System.arraycopy(rows[r], 0, values, r * dimension, dimension);
    }
    return new Tensor(name, new int[] {rows.length, dimension}, values);
  }

  /**
   * {@return a tensor of the given 1-D values}
   *
   * @param name   The tensor name.
   * @param values The values.
   */
  static Tensor vector(String name, float[] values) {
    return new Tensor(name, new int[] {values.length}, values);
  }

  /**
   * Writes a safetensors file holding the given tensors as {@code F32}, header first, data in
   * declaration order.
   *
   * @param file    The file to write.
   * @param tensors The tensors, in the order they should appear in the header and data.
   * @throws IOException Thrown if writing the file fails.
   */
  static void write(Path file, Tensor... tensors) throws IOException {
    write(file, "F32", tensors);
  }

  /**
   * Writes a quantized table the way Model2Vec saves one: an {@code F32} matrix named
   * {@code embeddings} followed by an {@code I64} tensor named {@code mapping} that points each
   * token id at a matrix row.
   *
   * @param file    The file to write.
   * @param matrix  The table rows.
   * @param mapping The matrix row of every token id.
   * @throws IOException Thrown if writing the file fails.
   */
  static void writeWithMapping(Path file, float[][] matrix, long[] mapping) throws IOException {
    writeWithMapping(file, matrix, new float[0], mapping);
  }

  /**
   * Writes a quantized table with per-token weights the way Model2Vec saves one: an {@code F32}
   * matrix named {@code embeddings}, an {@code F32} tensor named {@code weights} with one value
   * per token id when {@code weights} is not empty, and an {@code I64} tensor named
   * {@code mapping} that points each token id at a matrix row.
   *
   * @param file    The file to write.
   * @param matrix  The table rows.
   * @param weights The weight of every token id; empty for none.
   * @param mapping The matrix row of every token id.
   * @throws IOException Thrown if writing the file fails.
   */
  static void writeWithMapping(Path file, float[][] matrix, float[] weights, long[] mapping)
      throws IOException {
    final Tensor table = matrix("embeddings", matrix);
    final int tableBytes = table.values().length * Float.BYTES;
    final int weightBytes = weights.length * Float.BYTES;
    final int mappingBytes = mapping.length * Long.BYTES;
    final ByteBuffer data = ByteBuffer.allocate(tableBytes + weightBytes + mappingBytes)
        .order(ByteOrder.LITTLE_ENDIAN);
    for (final float value : table.values()) {
      data.putFloat(value);
    }
    for (final float value : weights) {
      data.putFloat(value);
    }
    for (final long value : mapping) {
      data.putLong(value);
    }
    final int mappingStart = tableBytes + weightBytes;
    final String weightsHeader = weights.length == 0 ? ""
        : "\"weights\":{\"dtype\":\"F32\",\"shape\":[" + weights.length
            + "],\"data_offsets\":[" + tableBytes + "," + mappingStart + "]},";
    final String header = "{\"embeddings\":{\"dtype\":\"F32\",\"shape\":[" + matrix.length
        + "," + matrix[0].length + "],\"data_offsets\":[0," + tableBytes + "]},"
        + weightsHeader
        + "\"mapping\":{\"dtype\":\"I64\",\"shape\":[" + mapping.length
        + "],\"data_offsets\":[" + mappingStart + "," + (mappingStart + mappingBytes) + "]}}";
    final byte[] headerBytes = header.getBytes(StandardCharsets.UTF_8);
    final ByteBuffer out = ByteBuffer.allocate(8 + headerBytes.length + data.capacity())
        .order(ByteOrder.LITTLE_ENDIAN);
    out.putLong(headerBytes.length);
    out.put(headerBytes);
    out.put(data.array());
    Files.write(file, out.array());
  }

  /**
   * Writes a safetensors file encoding each tensor value as {@code dtype}, one of {@code F32},
   * {@code F16} (IEEE half), or {@code BF16} (bfloat16). The {@link Tensor} values stay
   * {@code float}; they are converted to the target dtype's bytes here.
   *
   * @param file    The file to write.
   * @param dtype   The dtype to encode every value as.
   * @param tensors The tensors, in the order they should appear in the header and data.
   * @throws IllegalArgumentException Thrown if {@code dtype} is not one of the three supported.
   * @throws IOException Thrown if writing the file fails.
   */
  static void write(Path file, String dtype, Tensor... tensors) throws IOException {
    final int elementBytes = switch (dtype) {
      case "F32" -> Float.BYTES;
      case "F16", "BF16" -> Short.BYTES;
      default -> throw new IllegalArgumentException("unsupported test dtype: " + dtype);
    };
    final ByteArrayOutputStream data = new ByteArrayOutputStream();
    final StringJoiner header = new StringJoiner(",", "{", "}");
    int offset = 0;
    for (final Tensor tensor : tensors) {
      final ByteBuffer buffer =
          ByteBuffer.allocate(tensor.values().length * elementBytes).order(ByteOrder.LITTLE_ENDIAN);
      for (final float value : tensor.values()) {
        switch (dtype) {
          case "F32" -> buffer.putFloat(value);
          case "F16" -> buffer.putShort(Float.floatToFloat16(value));
          case "BF16" -> buffer.putShort((short) (Float.floatToIntBits(value) >>> 16));
          default -> throw new IllegalArgumentException("unsupported test dtype: " + dtype);
        }
      }
      data.writeBytes(buffer.array());
      final StringJoiner shape = new StringJoiner(",", "[", "]");
      for (final int dimension : tensor.shape()) {
        shape.add(Integer.toString(dimension));
      }
      final int end = offset + tensor.values().length * elementBytes;
      header.add("\"" + tensor.name() + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape
          + ",\"data_offsets\":[" + offset + "," + end + "]}");
      offset = end;
    }
    final byte[] headerBytes = header.toString().getBytes(StandardCharsets.UTF_8);
    final ByteBuffer out = ByteBuffer.allocate(8 + headerBytes.length + data.size())
        .order(ByteOrder.LITTLE_ENDIAN);
    out.putLong(headerBytes.length);
    out.put(headerBytes);
    out.put(data.toByteArray());
    Files.write(file, out.array());
  }
}
