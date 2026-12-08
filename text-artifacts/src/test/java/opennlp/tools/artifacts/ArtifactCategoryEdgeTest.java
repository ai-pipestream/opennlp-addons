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

import java.util.List;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.Span;

import static opennlp.tools.artifacts.ArtifactTestSupport.cp;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Classifies the first and last code point of each range a type covers, and the code
 * points just outside it.
 */
class ArtifactCategoryEdgeTest {

  private static final String NONE = "none";

  private static final CursorArtifactDetector DETECTOR = new CursorArtifactDetector();

  /**
   * Places one code point between spaces and checks the finding.
   *
   * @param codePoint The code point.
   * @param type The expected type, or {@link #NONE} for no finding.
   */
  private static void assertClass(int codePoint, String type) {
    final String text = "x " + cp(codePoint) + " y";
    final List<TextArtifact> expected = NONE.equals(type) ? List.of()
        : List.of(new TextArtifact(new Span(2, 2 + Character.charCount(codePoint)), type));
    assertEquals(expected, DETECTOR.detect(text), () -> Integer.toHexString(codePoint));
  }

  /**
   * Classifies the edges of the control, noncharacter, private use, bidi, replacement,
   * zero-width, variation selector and tag ranges. Zero-width characters and variation
   * selectors follow a space here, so a single one is reported.
   *
   * @param hex The code point in hexadecimal.
   * @param type The expected type, or {@code none}.
   */
  @ParameterizedTest
  @CsvSource({
      "0000, control", "0008, control", "0009, none", "000D, none", "000E, control",
      "001C, control", "001F, control", "0020, none", "007E, none", "007F, control",
      "0080, control", "0084, control", "0085, none", "0086, control", "009F, control",
      "00A0, none",
      "FDCF, none", "FDD0, noncharacter", "FDEF, noncharacter", "FDF0, none",
      "E000, private-use", "F8FF, private-use", "F900, none", "EFFFD, none",
      "F0000, private-use", "FFFFD, private-use", "100000, private-use",
      "10FFFD, private-use",
      "061B, none", "061C, bidi-control", "200E, bidi-control", "200F, bidi-control",
      "2029, none", "202A, bidi-control", "202E, bidi-control", "202F, none", "2065, none",
      "2066, bidi-control", "2069, bidi-control", "206A, none",
      "FFFC, none", "FFFD, replacement",
      "00AD, zero-width", "180E, zero-width", "200A, none", "200B, zero-width",
      "200C, zero-width", "200D, zero-width", "2060, zero-width", "2064, zero-width",
      "FEFF, zero-width", "FEFE, none",
      "180A, none", "180B, zero-width", "180D, zero-width", "180F, zero-width",
      "FE00, zero-width", "FE0F, zero-width", "FE10, none", "E00FF, none",
      "E0100, zero-width", "E01EF, zero-width", "E01F0, none",
      "E0000, unicode-tag", "E0001, unicode-tag", "E0020, unicode-tag",
      "E007F, unicode-tag", "E0080, none"})
  void testRangeEdges(String hex, String type) {
    assertClass(Integer.parseInt(hex, 16), type);
  }

  /**
   * @return The last three code points of each of the 17 planes with their type: the
   *         two noncharacters, and before them U+FFFD, a private-use code point in
   *         planes 15 and 16, or an unassigned one.
   */
  private static Stream<Arguments> planeEnds() {
    return IntStream.rangeClosed(0, 16).boxed().flatMap(plane -> Stream.of(
        Arguments.of(plane << 16 | 0xFFFD, plane == 0 ? TextArtifact.TYPE_REPLACEMENT
            : plane >= 15 ? TextArtifact.TYPE_PRIVATE_USE : NONE),
        Arguments.of(plane << 16 | 0xFFFE, TextArtifact.TYPE_NONCHARACTER),
        Arguments.of(plane << 16 | 0xFFFF, TextArtifact.TYPE_NONCHARACTER)));
  }

  /**
   * Reports U+xFFFE and U+xFFFF as noncharacters in every plane.
   *
   * @param codePoint The code point.
   * @param type The expected type, or {@code none}.
   */
  @ParameterizedTest
  @MethodSource("planeEnds")
  void testEveryPlaneEndsInTwoNoncharacters(int codePoint, String type) {
    assertClass(codePoint, type);
  }

  /**
   * @return Surrogate code units in every order, with the expected findings.
   */
  private static Stream<Arguments> surrogates() {
    final String unpaired = TextArtifact.TYPE_UNPAIRED_SURROGATE;
    return Stream.of(
        Arguments.of("\uDC00\uD800", List.of(new TextArtifact(new Span(0, 2), unpaired))),
        Arguments.of("a\uD800", List.of(new TextArtifact(new Span(1, 2), unpaired))),
        Arguments.of("\uDC00a", List.of(new TextArtifact(new Span(0, 1), unpaired))),
        Arguments.of("\uD800\uD800\uDC00", List.of(new TextArtifact(new Span(0, 1), unpaired))),
        Arguments.of("\uD800\uDC00\uDC00", List.of(new TextArtifact(new Span(2, 3), unpaired))),
        Arguments.of("\uD800\uDC00", List.of()),
        Arguments.of("\uDBFF\uDFFF",
            List.of(new TextArtifact(new Span(0, 2), TextArtifact.TYPE_NONCHARACTER))),
        Arguments.of("\uDBFF\uDFFD",
            List.of(new TextArtifact(new Span(0, 2), TextArtifact.TYPE_PRIVATE_USE))),
        Arguments.of("\uDB80\uDC00\uDBFF",
            List.of(new TextArtifact(new Span(0, 2), TextArtifact.TYPE_PRIVATE_USE),
                new TextArtifact(new Span(2, 3), unpaired))));
  }

  /**
   * Reads a high surrogate followed by a low one as one code point and reports every
   * other surrogate code unit.
   *
   * @param text The text.
   * @param expected The expected findings.
   */
  @ParameterizedTest
  @MethodSource("surrogates")
  void testSurrogatesInEveryOrder(String text, List<TextArtifact> expected) {
    assertEquals(expected, DETECTOR.detect(text));
  }
}
