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
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the examples of the safetensors section in the embeddings chapter of the add-ons manual,
 * with the model path pointed at a file the test writes. A change here belongs in the chapter
 * too.
 */
class SafetensorsExampleTest {

  /** The file name the chapter examples read. */
  private static final String MODEL_FILE_NAME = "model.safetensors";

  @Test
  void testReadsTheSingleMatrix(@TempDir Path dir) throws IOException {
    final Path model = dir.resolve(MODEL_FILE_NAME);
    final float[] written = {0.5f, -1f, 2f, 0f, 3.25f, -4f};
    SafetensorsWriter.writeMatrix(model, 2, 3, written);

    // The chapter example, reading the file written above.
    SafetensorsFile file = SafetensorsFile.read(model);
    String name = file.singleMatrixTensorName();
    TensorInfo info = file.tensorInfo(name);
    int[] shape = info.shape();          // rows, columns
    float[] values = file.readFloats(name);

    assertEquals("embeddings", name);
    assertEquals("F32", info.dtype());
    assertArrayEquals(new int[] {2, 3}, shape);
    assertArrayEquals(written, values);
  }

  @Test
  void testListsTheTensorsAndReadsAMapping(@TempDir Path dir) throws IOException {
    final Path model = dir.resolve(MODEL_FILE_NAME);
    writeQuantizedTable(model, new float[] {1, 2, 3, -1, -2, -3}, new long[] {1, 0, 0, 1});

    // The chapter example, reading the file written above.
    SafetensorsFile file =
        SafetensorsFile.read(model);
    List<String> summary = new ArrayList<>();
    for (String name : file.tensorNames()) {
      TensorInfo info = file.tensorInfo(name);
      summary.add(name + " " + info.dtype() + " "
          + Arrays.toString(info.shape()));
    }
    int[] rowOfToken = file.readInts("mapping");
    float[] table = file.readFloats("embeddings");

    assertEquals(List.of("embeddings F32 [2, 3]", "mapping I64 [4]"), summary);
    assertArrayEquals(new int[] {1, 0, 0, 1}, rowOfToken);
    assertArrayEquals(new float[] {1, 2, 3, -1, -2, -3}, table);
  }

  /**
   * Writes a table the way Model2Vec saves a quantized one: a 2 by 3 {@code F32} matrix named
   * {@code embeddings}, then an {@code I64} tensor named {@code mapping} with the matrix row of
   * each token id.
   *
   * @param file    The file to write.
   * @param matrix  The six matrix values, row-major.
   * @param mapping The matrix row of each token id.
   * @throws IOException Thrown if writing fails.
   */
  private void writeQuantizedTable(Path file, float[] matrix, long[] mapping)
      throws IOException {
    final int matrixBytes = matrix.length * Float.BYTES;
    final int dataBytes = matrixBytes + mapping.length * Long.BYTES;
    final String header = "{\"embeddings\":{\"dtype\":\"F32\",\"shape\":[2,3],"
        + "\"data_offsets\":[0," + matrixBytes + "]},\"mapping\":{\"dtype\":\"I64\",\"shape\":["
        + mapping.length + "],\"data_offsets\":[" + matrixBytes + "," + dataBytes + "]}}";
    final byte[] headerBytes = header.getBytes(StandardCharsets.UTF_8);
    final ByteBuffer out = ByteBuffer.allocate(Long.BYTES + headerBytes.length + dataBytes)
        .order(ByteOrder.LITTLE_ENDIAN);
    out.putLong(headerBytes.length).put(headerBytes);
    for (final float value : matrix) {
      out.putFloat(value);
    }
    for (final long value : mapping) {
      out.putLong(value);
    }
    Files.write(file, out.array());
  }
}
