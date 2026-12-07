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

package opennlp.tools.assets;

import java.time.Duration;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests that the scan stays linear on large inputs shaped to make a detection restart
 * inside text it already read. A scan that restarts at every candidate inside a long run
 * takes minutes on these inputs; a linear scan takes milliseconds.
 */
public class AssetLargeInputTest {

  /** The time a linear scan of every input needs, with a wide margin for slow machines. */
  private static final Duration LIMIT = Duration.ofSeconds(10);

  /** The repeat count that makes each input several hundred thousand characters long. */
  private static final int REPEAT = 100_000;

  private final CursorAssetDetector detector =
      new CursorAssetDetector().withHexDumps().withUnknownBase64().withSoftLineBreaks();

  /**
   * Inputs that each offer a candidate at many positions, none of them an asset.
   *
   * @return A name and the input text.
   */
  private static Stream<Arguments> largeInputs() {
    return Stream.of(
        Arguments.of("hex pairs separated by spaces", "00 ".repeat(REPEAT)),
        Arguments.of("hex pairs separated by colons", "00:".repeat(REPEAT)),
        Arguments.of("prefixed hex pairs", "0x00, ".repeat(REPEAT)),
        Arguments.of("hex lines", "00 00 00 00\n".repeat(REPEAT / 4)),
        Arguments.of("hex pairs touching a letter at the end", "00 ".repeat(REPEAT) + "00g"),
        Arguments.of("one long base64 run", "A".repeat(REPEAT * 4)),
        Arguments.of("short base64 words", "Ab ".repeat(REPEAT)),
        Arguments.of("dotted segments", "eyJhbGciOiJIUzI1NiJ9.".repeat(REPEAT / 4)),
        Arguments.of("path segments", "ab/".repeat(REPEAT)),
        Arguments.of("data URI schemes", "data:".repeat(REPEAT)),
        Arguments.of("PEM begin lines", "-----BEGIN CERTIFICATE-----\n".repeat(REPEAT / 4)),
        Arguments.of("PEM bodies without end lines",
            ("-----BEGIN CERTIFICATE-----\n" + "A".repeat(64) + "\n").repeat(REPEAT / 10)),
        Arguments.of("soft line breaks", ("A".repeat(10) + "=\n").repeat(REPEAT / 4)),
        Arguments.of("MIME lines", ("A".repeat(76) + "\r\n").repeat(REPEAT / 20)));
  }

  /**
   * Scans a large input within the time limit.
   *
   * @param name The input shape.
   * @param text The input.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("largeInputs")
  void testScanIsLinear(String name, String text) {
    final List<EmbeddedAsset> assets =
        assertTimeoutPreemptively(LIMIT, () -> detector.detect(text), name);
    for (final EmbeddedAsset asset : assets) {
      assertTrue(asset.span().getEnd() <= text.length(), name);
    }
  }
}
