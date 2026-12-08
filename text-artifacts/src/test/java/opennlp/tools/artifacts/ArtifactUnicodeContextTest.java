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
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;

import static opennlp.tools.artifacts.ArtifactTestSupport.cp;
import static opennlp.tools.artifacts.ArtifactTestSupport.tags;
import static org.junit.jupiter.api.Assertions.assertEquals;

/** Checks Unicode tag syntax and combining marks next to joining controls. */
public class ArtifactUnicodeContextTest {

  /**
   * Supplies invalid tag specifications, including overlong hidden text.
   *
   * @return Tag text that cannot have flag syntax.
   */
  private static Stream<String> invalidFlagTags() {
    return Stream.of("gb", "g1eng", "1ab", "12a", "GBENG", "gb-eng", "gb12345",
        "00112345", "gb" + "a".repeat(29), "gbeng" + "secret".repeat(1000));
  }

  /**
   * Reports the complete tag run when a black flag precedes invalid tag syntax.
   *
   * @param specification The invalid tag specification.
   */
  @ParameterizedTest
  @MethodSource("invalidFlagTags")
  void testInvalidFlagTagsRemainVisibleToTheDetector(String specification) {
    final String hidden = tags(specification, true);
    final String text = cp(0x1F3F4) + hidden;
    assertEquals(List.of(new TextArtifact(new Span(2, text.length()),
        TextArtifact.TYPE_UNICODE_TAG)), new CursorArtifactDetector().detect(text));
  }

  /**
   * Leaves terminated flags with region or subdivision syntax unreported.
   *
   * @param specification The tag specification.
   */
  @ParameterizedTest
  @ValueSource(strings = {"gbeng", "gbsct", "gbwls", "usca", "001", "419", "gb1234", "001abcd"})
  void testFlagTagSyntaxIsPreserved(String specification) {
    assertEquals(List.of(), new CursorArtifactDetector().detect(
        cp(0x1F3F4) + tags(specification, true)));
  }

  /**
   * Supplies letter contexts with combining marks next to a joining control.
   *
   * @return Script labels and source text.
   */
  private static Stream<Arguments> letterContexts() {
    return Stream.of(
        Arguments.of("Malayalam ZWNJ", cp(0x0D26, 0x0D43, 0x0D15, 0x0D4D, 0x200C,
            0x0D38, 0x0D3E, 0x0D15, 0x0D4D, 0x0D37, 0x0D3F)),
        Arguments.of("Sinhala ZWJ", cp(0x0DC1, 0x0DCA, 0x200D, 0x0DBB, 0x0DD3,
            0x20, 0x0DBD, 0x0D82, 0x0D9A, 0x0DCF)),
        Arguments.of("marks before and after", cp(0x0628, 0x064E, 0x200C, 0x0650, 0x0628)),
        Arguments.of("decomposed accent", cp('e', 0x0301, 0x200B, 'x')),
        Arguments.of("supplementary letters", cp(0x10400, 0x0301, 0x200C, 0x10401)));
  }

  /**
   * Keeps a single joining control between letters when marks intervene.
   *
   * @param script The script or context label.
   * @param text The source text.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("letterContexts")
  void testMarksDoNotBreakLetterContext(String script, String text) {
    assertEquals(List.of(), new CursorArtifactDetector(
        Set.of(TextArtifact.TYPE_ZERO_WIDTH)).detect(text), script);
  }

  /**
   * Supplies combining-mark contexts without letters on both sides.
   *
   * @return Code points surrounding a zero-width character.
   */
  private static Stream<String> nonLetterContexts() {
    return Stream.of(cp('.', 0x0301, 0x200C, 'x'), cp('x', 0x200C, 0x0301, '.'),
        cp(0x0301, 0x200C, 'x'), cp('x', 0x200C, 0x0301),
        cp('a', '.', 0x0301, 0x200B, 'b'), cp('a', 0x0301, 0x200B, 0x200B, 'b'));
  }

  /**
   * Does not treat punctuation, missing letters, or repeated joiners as letter context.
   *
   * @param text The source text.
   */
  @ParameterizedTest
  @MethodSource("nonLetterContexts")
  void testMarksDoNotHideIsolatedZeroWidthCharacters(String text) {
    final var artifacts = new CursorArtifactDetector(
        Set.of(TextArtifact.TYPE_ZERO_WIDTH)).detect(text);
    assertEquals(1, artifacts.size());
    assertEquals(TextArtifact.TYPE_ZERO_WIDTH, artifacts.get(0).type());
  }

  /**
   * Supplies invisible format characters outside a letter context, with the covered text.
   *
   * @return Source text and the reported span.
   */
  private static Stream<Arguments> invisibleFormatCharacters() {
    return Stream.of(
        Arguments.of(cp(0x00AD) + "word", new Span(0, 1)),
        Arguments.of("word" + cp(0x00AD), new Span(4, 5)),
        Arguments.of("litiga" + cp(0x00AD) + "\ntion", new Span(6, 7)),
        Arguments.of(cp('a', 0x00AD, 0x00AD, 'b'), new Span(1, 3)),
        Arguments.of(cp('x', 0x2062), new Span(1, 2)),
        Arguments.of(cp('f', 0x2061, '('), new Span(1, 2)),
        Arguments.of(cp('1', 0x2063, '2'), new Span(1, 2)),
        Arguments.of(cp('1', 0x2064, '2'), new Span(1, 2)),
        Arguments.of(cp('1', 0x180E, '2'), new Span(1, 2)),
        Arguments.of(cp('a', 0x2063, 0x200B, 'b'), new Span(1, 3)));
  }

  /**
   * Reports the soft hyphen, the invisible operators and the Mongolian vowel separator
   * like the zero-width characters.
   *
   * @param text The source text.
   * @param span The expected span.
   */
  @ParameterizedTest
  @MethodSource("invisibleFormatCharacters")
  void testInvisibleFormatCharactersAreReported(String text, Span span) {
    assertEquals(List.of(new TextArtifact(span, TextArtifact.TYPE_ZERO_WIDTH)),
        new CursorArtifactDetector().detect(text));
  }

  /**
   * A single invisible format character between letters is left unreported.
   *
   * @param text The source text.
   */
  @ParameterizedTest
  @ValueSource(strings = {"Silben\u00ADtrennung", "x\u2062y", "\u1828\u180E\u1820"})
  void testInvisibleFormatCharacterBetweenLettersIsKept(String text) {
    assertEquals(List.of(), new CursorArtifactDetector().detect(text));
  }

  /**
   * Supplies variation selectors with no base or in runs, with the reported span.
   *
   * @return Source text and the reported span.
   */
  private static Stream<Arguments> strayVariationSelectors() {
    final StringBuilder smuggled = new StringBuilder().appendCodePoint(0x1F600);
    for (final char c : "secret".toCharArray()) {
      smuggled.appendCodePoint(0xE0100 + c);
    }
    return Stream.of(
        Arguments.of(cp(0xFE0F) + "text", new Span(0, 1)),
        Arguments.of("a " + cp(0xFE0E) + "b", new Span(2, 3)),
        Arguments.of("line\n" + cp(0xE0100) + "x", new Span(5, 7)),
        Arguments.of(cp('a', 0xFE0F, 0xFE0F, 'b'), new Span(1, 3)),
        Arguments.of(cp(0x2764, 0xFE0F, 0xFE0F), new Span(1, 3)),
        Arguments.of(cp(0x1820, 0x180B, 0x180C), new Span(1, 3)),
        Arguments.of(cp('x', 0x200B, 0x200B, 0xFE0F, 0xFE0F, 'y'), new Span(1, 5)),
        Arguments.of(smuggled.toString(), new Span(2, smuggled.length())));
  }

  /**
   * Reports a variation selector with no base, after whitespace or at the start, and a
   * run of two or more, which no variation sequence has. Hidden data can be written as
   * such a run after an emoji.
   *
   * @param text The source text.
   * @param span The expected span.
   */
  @ParameterizedTest
  @MethodSource("strayVariationSelectors")
  void testStrayVariationSelectorsAreReported(String text, Span span) {
    assertEquals(List.of(new TextArtifact(span, TextArtifact.TYPE_ZERO_WIDTH)),
        new CursorArtifactDetector().detect(text));
  }

  /**
   * Leaves single variation selectors after a base unreported: emoji and text
   * presentation, a keycap, a flag ZWJ sequence, an ideographic variation sequence and a
   * Mongolian free variation selector.
   *
   * @param text The source text.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u2764\uFE0F", "\u263A\uFE0E", "#\uFE0F\u20E3",
      "\uD83C\uDFF3\uFE0F\u200D\uD83C\uDF08", "\u845B\uDB40\uDD00", "\u1820\u180B\u1821",
      "\u2229\uFE00"})
  void testVariationSequencesAreKept(String text) {
    assertEquals(List.of(), new CursorArtifactDetector().detect(text));
  }

  /** Variation selectors are not reported when the zero-width type is not selected. */
  @Test
  void testVariationSelectorsFollowTheZeroWidthType() {
    final String text = cp(0xFE0F, 'a', 0xFE0F, 0xFE0F);
    assertEquals(List.of(), new CursorArtifactDetector(
        Set.of(TextArtifact.TYPE_CONTROL)).detect(text));
    assertEquals(List.of(new TextArtifact(new Span(0, 1), TextArtifact.TYPE_ZERO_WIDTH),
        new TextArtifact(new Span(2, 4), TextArtifact.TYPE_ZERO_WIDTH)),
        new CursorArtifactDetector(Set.of(TextArtifact.TYPE_ZERO_WIDTH)).detect(text));
  }
}
