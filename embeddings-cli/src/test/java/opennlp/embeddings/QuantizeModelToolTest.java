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
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.embeddings.cmdline.QuantizeModelTool;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the {@code QuantizeModel} command on small model directories and checks what it writes
 * and prints.
 */
class QuantizeModelToolTest {

  /**
   * Runs the tool with standard output captured.
   *
   * @param args The tool arguments.
   * @return The lines the tool printed, in order.
   */
  private List<String> run(String... args) {
    final PrintStream console = System.out;
    final ByteArrayOutputStream printed = new ByteArrayOutputStream();
    try (PrintStream capture = new PrintStream(printed, true, StandardCharsets.UTF_8)) {
      System.setOut(capture);
      new QuantizeModelTool().run(args);
    } finally {
      System.setOut(console);
    }
    return printed.toString(StandardCharsets.UTF_8).lines().toList();
  }

  /**
   * Runs the manual's command on a table of 2,000 rows of 256 standard normal values, the shape
   * of a small distilled model, and checks the three lines the manual shows.
   *
   * @param dir The model directory.
   * @throws IOException Thrown if the fixture cannot be written.
   */
  @Test
  void testQuantizesATableAsTheManualShows(@TempDir Path dir) throws IOException {
    final Random random = new Random(42);
    final float[][] rows = new float[2_000][256];
    for (float[] row : rows) {
      for (int d = 0; d < row.length; d++) {
        row[d] = (float) random.nextGaussian();
      }
    }
    SafetensorsTestFiles.write(dir.resolve(ModelFileNames.SAFETENSORS),
        SafetensorsTestFiles.matrix("embeddings", rows));

    final List<String> lines = run("-modelDir", dir.toString(), "-bits", "4");

    // 2,000 rows of 128 code bytes and two doubles, behind a 93-byte header and grid.
    assertEquals(288_093, Files.size(dir.resolve(ModelFileNames.QUANTIZED)));
    assertEquals(List.of(
        "Quantized 2000 rows of dimension 256 to 4 bits",
        "Size: 2,048,084 bytes safetensors, 288,093 bytes quantized (7.1x smaller)",
        "Verified from disk: mean cosine 0.9954 between original and reconstructed rows "
            + "(1024 sampled)"), lines);
  }

  @Test
  void testReportsATableWithoutDirectionWithoutACosine(@TempDir Path dir) throws IOException {
    final Path safetensors = dir.resolve(ModelFileNames.SAFETENSORS);
    SafetensorsTestFiles.write(safetensors,
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{0f, 0f}, {0f, 0f}}));

    final List<String> lines = run("-modelDir", dir.toString(), "-bits", "4");

    // Two zero rows of two floats are smaller as floats than with a scale and a norm each.
    final long safetensorsBytes = Files.size(safetensors);
    final long quantizedBytes = Files.size(dir.resolve(ModelFileNames.QUANTIZED));
    assertEquals(List.of(
        "Quantized 2 rows of dimension 2 to 4 bits",
        "Size: " + safetensorsBytes + " bytes safetensors, " + quantizedBytes
            + " bytes quantized (1.4x larger)",
        "Verified from disk: every sampled row is zero, so no cosine was measured "
            + "(2 sampled)"), lines);
  }
}
