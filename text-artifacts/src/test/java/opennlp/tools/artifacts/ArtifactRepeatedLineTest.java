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

package opennlp.tools.artifacts;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Checks how repeated lines are split, trimmed and compared. */
class ArtifactRepeatedLineTest {

  private static final CursorArtifactDetector LINES =
      new CursorArtifactDetector(Set.of(TextArtifact.TYPE_REPEATED_LINE));

  /**
   * Lists the covered text of each finding.
   *
   * @param text The text.
   * @param found The findings.
   * @return The covered text, in order.
   */
  private static List<String> covered(String text, List<TextArtifact> found) {
    final List<String> lines = new ArrayList<>();
    for (final TextArtifact artifact : found) {
      assertEquals(TextArtifact.TYPE_REPEATED_LINE, artifact.type());
      lines.add(artifact.span().getCoveredText(text).toString());
    }
    return lines;
  }

  /**
   * Ends a line at each mandatory break of UAX #14, and reports the lines without it.
   *
   * @param separator The line break.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\n", "\r", "\r\n", "\u000B", "\f", "\u0085", "\u2028", "\u2029",
      "\n\n", "\r\n\r\n"})
  void testEveryMandatoryBreakEndsALine(String separator) {
    final String text = "Running head" + separator + "Running head" + separator + "Running head";
    final List<TextArtifact> found = LINES.detect(text);
    assertEquals(List.of("Running head", "Running head", "Running head"), covered(text, found));
    final int step = "Running head".length() + separator.length();
    for (int k = 0; k < 3; k++) {
      assertEquals(new Span(k * step, k * step + 12), found.get(k).span());
    }
  }

  /** Mixes the breaks of several platforms in one text. */
  @Test
  void testMixedBreaksInOneText() {
    final String text = "Head\u2028Head\r\nHead\rbody\nHead\u0085Head";
    assertEquals(List.of("Head", "Head", "Head", "Head", "Head"),
        covered(text, LINES.detect(text)));
  }

  /** Breaks other than the mandatory ones, such as a tab, do not end a line. */
  @Test
  void testOtherSeparatorsDoNotEndALine() {
    final String text = "Head\tHead\tHead\u001CHead\u001EHead";
    assertEquals(List.of(), LINES.detect(text));
  }

  /** Trims {@code White_Space} at both ends, so the spans start and end on the text. */
  @Test
  void testSpansExcludeLeadingAndTrailingWhitespace() {
    final String text = "  Head \t\n\u3000Head\u00A0\n\u2007Head\u202F\n";
    final List<TextArtifact> found = LINES.detect(text);
    assertEquals(List.of("Head", "Head", "Head"), covered(text, found));
    assertEquals(new Span(2, 6), found.get(0).span());
  }

  /** Reads every inner run of {@code White_Space} as one space. */
  @Test
  void testWhitespaceRunsOfAnyKindFold() {
    final String text = "Page one\nPage\u3000one\nPage \t\u2007 one\nPageone\n";
    assertEquals(List.of("Page one", "Page\u3000one", "Page \t\u2007 one"),
        covered(text, LINES.detect(text)));
  }

  /** Reads every run of decimal digits as one digit, in any script and in any plane. */
  @Test
  void testDigitRunsOfAnyScriptFold() {
    final String text = "Page 7 of 9\nPage 123 of 9\nPage \u0967\u0968 of \u0669\n"
        + "Page \uD835\uDFCE\uD835\uDFCF of 9\nPage \u2163 of 9\nPage 7of 9\n";
    assertEquals(List.of("Page 7 of 9", "Page 123 of 9", "Page \u0967\u0968 of \u0669",
        "Page \uD835\uDFCE\uD835\uDFCF of 9"), covered(text, LINES.detect(text)));
  }

  /** Letters outside the Basic Multilingual Plane make a line take part. */
  @Test
  void testSupplementaryLettersAreAlphabetic() {
    final String deseret = "\uD801\uDC00\uD801\uDC01";
    final String text = deseret + "\n" + deseret + "\n" + deseret;
    assertEquals(List.of(deseret, deseret, deseret), covered(text, LINES.detect(text)));
  }

  /** Compares case and marks as written: lines that differ in either do not match. */
  @Test
  void testCaseAndMarksAreKept() {
    final String text = "Head\nHEAD\nhead\nHe\u0301ad\nHead\n";
    assertEquals(List.of(), LINES.detect(text));
  }

  /** Empty and blank lines at the edges and in between are not lines that repeat. */
  @Test
  void testBlankLinesAreNotCompared() {
    final String text = "\n\n \t\n\u3000\nHead\n\nHead\n \nHead\n\n";
    assertEquals(List.of("Head", "Head", "Head"), covered(text, LINES.detect(text)));
  }

  /** A text without a line break is one line, which cannot repeat. */
  @Test
  void testTextWithoutABreakIsOneLine() {
    assertEquals(List.of(), LINES.withRepeatedLines(2).detect("Head Head Head"));
  }
}
