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

package opennlp.tools.noise;

import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Tests document statistics: counts, ratios, Unicode lines and validation. */
class NoiseStatsTest {

  private static final double DELTA = 1e-9;

  @Test
  void testCountsWordsLinesAndSymbols() {
    final NoiseStats stats = NoiseStats.of("# Title\nSome words here.\n\n... and more #tags\n");

    Assertions.assertEquals(45, stats.chars());
    Assertions.assertEquals(8, stats.words());
    Assertions.assertEquals(31, stats.wordChars());
    Assertions.assertEquals(3, stats.lines());
    Assertions.assertEquals(3, stats.symbols());
    Assertions.assertEquals(3.0 / 8, stats.symbolToWordRatio(), DELTA);
    Assertions.assertEquals(31.0 / 8, stats.meanWordLength(), DELTA);
    Assertions.assertEquals(1.0 / 3, stats.terminalPunctuationFraction(), DELTA);
    Assertions.assertEquals(0.0, stats.duplicateLineFraction(), DELTA);
  }

  @Test
  void testDuplicateLines() {
    final NoiseStats stats = NoiseStats.of("Buy now!\n  Buy now!  \nHello there.\nBuy now!");

    Assertions.assertEquals(4, stats.lines());
    Assertions.assertEquals(2, stats.duplicateLines());
    Assertions.assertEquals(0.5, stats.duplicateLineFraction(), DELTA);
    Assertions.assertEquals(43, stats.chars());
    Assertions.assertEquals(16.0 / 43, stats.duplicateLineCharFraction(), DELTA);
    Assertions.assertEquals(1.0, stats.terminalPunctuationFraction(), DELTA);
  }

  @Test
  void testEllipsisAndLongStopRunsCountOnce() {
    final NoiseStats stats = NoiseStats.of("wait… then.... then.. go");

    Assertions.assertEquals(2, stats.symbols());
  }

  @Test
  void testUnicodeLinesAndCodePoints() {
    final NoiseStats stats = NoiseStats.of("这是一句话。\r\n𝕒𝕓𝕔 «quoted»\u2028done");

    Assertions.assertEquals(3, stats.lines());
    Assertions.assertEquals(25, stats.chars());
    Assertions.assertEquals(2.0 / 3, stats.terminalPunctuationFraction(), DELTA);
    Assertions.assertEquals(4, stats.words());
    Assertions.assertEquals(18.0 / 4, stats.meanWordLength(), DELTA);
  }

  /**
   * Lines that end a sentence in other scripts, or close a quotation with any quotation
   * mark, are terminal.
   *
   * @param line The line.
   */
  @ParameterizedTest
  @ValueSource(strings = {"「はい、そうです。」", "『本当？』", "„Ja, gern.“", "‚Ja.‘", "»Ja, gern.«",
      "‹Oui.›", "Բարեւ ձեզ։", "ሰላም ነው።", "မင်္ဂလာပါ။", "សួស្តី។", "जय जय॥", "བཀྲ་ཤིས་བདེ་ལེགས།",
      "Τι κάνεις\u037E", "はい｡", "ආයුබෝවන්෴", "What‼", "Really⁇", "Was it⁈", "Truly⁉"})
  void testTerminalPunctuationOfOtherScripts(String line) {
    Assertions.assertEquals(1.0, NoiseStats.of(line).terminalPunctuationFraction(), DELTA,
        line);
  }

  /**
   * Lines that end in a bracket that is not a quotation mark, or in other punctuation, are
   * not terminal.
   *
   * @param line The line.
   */
  @ParameterizedTest
  @ValueSource(strings = {"(See above.)", "Items:", "【見出し】", "Hello,", "see [1]", "a-"})
  void testOtherClosingPunctuationIsNotTerminal(String line) {
    Assertions.assertEquals(0.0, NoiseStats.of(line).terminalPunctuationFraction(), DELTA,
        line);
  }

  @Test
  void testVerticalTabAndFormFeedBreakLines() {
    final NoiseStats stats = NoiseStats.of("one\u000Btwo\fthree\u0085four\u2029five");

    Assertions.assertEquals(5, stats.lines());
    Assertions.assertEquals(5, stats.words());
  }

  @Test
  void testPunctuationOnlyTokensAreNotWords() {
    final NoiseStats stats = NoiseStats.of("\u00AB \u2026 \uD804\uDC47 ok.");

    Assertions.assertEquals(1, stats.words());
    Assertions.assertEquals(2, stats.wordChars());
    Assertions.assertEquals(1, stats.symbols());
  }

  @Test
  void testRejectsInconsistentCounts() {
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new NoiseStats(-1, 0, 0, 0, 0, 0, 0, 0));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new NoiseStats(1, 2, 2, 0, 0, 0, 0, 0));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new NoiseStats(1, 1, 1, 1, 0, 2, 0, 0));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new NoiseStats(1, 1, 1, 1, 0, 0, 1, 0));
    Assertions.assertEquals(new NoiseStats(3, 1, 3, 1, 0, 0, 0, 0), NoiseStats.of("abc"));
  }

  /**
   * Counts no text can produce are rejected: a line and a symbol take at least one code
   * point each, and a repeated line needs an earlier line.
   */
  @Test
  void testRejectsCountsNoTextProduces() {
    Assertions.assertEquals("lines and symbols must not exceed chars",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new NoiseStats(1, 0, 0, 2, 0, 0, 0, 0)).getMessage());
    Assertions.assertEquals("lines and symbols must not exceed chars",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new NoiseStats(1, 0, 0, 0, 2, 0, 0, 0)).getMessage());
    Assertions.assertEquals("duplicateLines must be less than lines",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new NoiseStats(4, 0, 0, 2, 0, 0, 2, 2)).getMessage());
    Assertions.assertEquals("terminalLines must not exceed lines",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new NoiseStats(4, 0, 0, 1, 0, 2, 0, 0)).getMessage());
    Assertions.assertEquals(new NoiseStats(5, 2, 2, 2, 2, 2, 1, 2), NoiseStats.of("#.\n#."));
  }

  @Test
  void testEmptyTextHasZeroRatios() {
    final NoiseStats stats = NoiseStats.of("");

    Assertions.assertEquals(List.of(0, 0, 0, 0),
        List.of(stats.chars(), stats.words(), stats.lines(), stats.symbols()));
    Assertions.assertEquals(0.0, stats.symbolToWordRatio(), DELTA);
    Assertions.assertEquals(0.0, stats.meanWordLength(), DELTA);
    Assertions.assertEquals(0.0, stats.terminalPunctuationFraction(), DELTA);
    Assertions.assertEquals(0.0, stats.duplicateLineCharFraction(), DELTA);
  }

  @Test
  void testRejectsNull() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> NoiseStats.of(null));
  }
}
