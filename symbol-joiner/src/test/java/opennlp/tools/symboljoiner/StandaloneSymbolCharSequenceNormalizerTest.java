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

package opennlp.tools.symboljoiner;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.CharBuffer;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.TextNormalizer;
import opennlp.tools.util.normalizer.UnicodeWhitespace;

/** Tests replacing symbols that stand alone in running text. */
class StandaloneSymbolCharSequenceNormalizerTest {

  private static final StandaloneSymbolCharSequenceNormalizer SYMBOLS =
      StandaloneSymbolCharSequenceNormalizer.getInstance();

  private static String normalize(String text) {
    final String plain = SYMBOLS.normalize(text).toString();
    Assertions.assertEquals(plain, SYMBOLS.normalizeAligned(text).normalizedString(), text);
    return plain;
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "Dungeons & Dragons|Dungeons and Dragons",
      "& more|and more",
      "more &|more and",
      "&|and",
      "50 % off|50 percent off",
      "see \u00A7 4 and \u00B6 2|see section 4 and paragraph 2",
      "& &|and and",
      "50 % off, R&D + QA \u00A9 2026|50 percent off, R&D plus QA copyright 2026",
      "&&&|&&&",
      "'& '|'and '",
  })
  void testStandaloneSymbolsBecomeWords(String text, String expected) {
    Assertions.assertEquals(expected, normalize(text));
  }

  @Test
  void testAnyUnicodeWhitespaceSeparatesASymbol() {
    Assertions.assertEquals("a\u00A0and\u2003b", normalize("a\u00A0\uFF06\u2003b"));
    Assertions.assertEquals("x\tat\ny", normalize("x\t@\ny"));
    Assertions.assertEquals("1\u3000plus\u20282", normalize("1\u3000\uFE62\u20282"));
    Assertions.assertEquals("a\tdegree\nb", normalize("a\t\u00B0\nb"));
    Assertions.assertEquals("\u00A0and", normalize("\u00A0&"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"R&D", "TSR\u00AE", "100%", "C++", "a@b.com", "",
      "plain text", "$ 5", "(&)", "TSR\u00AE\uFE0F", "\u00A9\uFE0F\uFE0F", "\u00A9\uFE00 2026",
      "a &\u0301 b"})
  void testSymbolsInsideWordsAreLeftAlone(String text) {
    Assertions.assertSame(text, SYMBOLS.normalize(text));
    Assertions.assertEquals(text, SYMBOLS.normalizeAligned(text).normalizedString());
  }

  @Test
  void testPresentationSelectorBelongsToTheSymbol() {
    final AlignedText aligned = SYMBOLS.normalizeAligned("Acme \u00AE\uFE0F 2026");

    Assertions.assertEquals("Acme registered 2026", aligned.normalizedString());
    Assertions.assertEquals(new Span(5, 7), aligned.toOriginalSpan(5, 15));
    Assertions.assertEquals(new Span(5, 15), aligned.toNormalizedSpan(5, 7));
    Assertions.assertEquals(new Span(16, 20), aligned.toNormalizedSpan(8, 12));
    Assertions.assertEquals("copyright 2026", normalize("\u00A9\uFE0E 2026"));
    Assertions.assertEquals("a trademark", normalize("a \u2122\uFE0F"));
  }

  @Test
  void testWordsMapBackToTheSymbol() {
    final AlignedText aligned = SYMBOLS.normalizeAligned("Dungeons & Dragons");

    Assertions.assertEquals("Dungeons and Dragons", aligned.normalizedString());
    Assertions.assertEquals(new Span(9, 10), aligned.toOriginalSpan(9, 12));
    Assertions.assertEquals(new Span(13, 20), aligned.toNormalizedSpan(11, 18));
  }

  @Test
  void testRunsInAnAlignedPipeline() {
    final OffsetAwareNormalizer pipeline = TextNormalizer.builder()
        .with(SYMBOLS)
        .fullCaseFold()
        .buildAligned();

    final AlignedText aligned = pipeline.normalizeAligned("Q & A");

    Assertions.assertEquals("q and a", aligned.normalizedString());
    Assertions.assertEquals(new Span(2, 3), aligned.toOriginalSpan(2, 5));
  }

  @ParameterizedTest
  @MethodSource("opennlp.tools.symboljoiner.SymbolWordsTest#mappedSymbols")
  void testEveryMappedSymbolStandsAlone(String symbol, String word) {
    Assertions.assertEquals("a " + word + " b", normalize("a " + symbol + " b"));
    Assertions.assertEquals(word, normalize(symbol));
    final String touching = "a" + symbol;
    Assertions.assertSame(touching, SYMBOLS.normalize(touching));
  }

  /** {@return the code points with the Unicode White_Space property} */
  static IntStream whitespace() {
    return IntStream.of(UnicodeWhitespace.codePoints());
  }

  @ParameterizedTest
  @MethodSource("whitespace")
  void testEveryWhiteSpaceCharacterSeparatesASymbol(int whitespace) {
    final String space = Character.toString(whitespace);

    Assertions.assertEquals("a" + space + "and" + space + "b",
        normalize("a" + space + "&" + space + "b"));
  }

  @Test
  void testLookalikesOfWhitespaceDoNotSeparateASymbol() {
    Assertions.assertEquals(6, UnicodeWhitespace.lookalikes().size());
    for (final UnicodeWhitespace.RelatedCharacter lookalike : UnicodeWhitespace.lookalikes()) {
      final String format = Character.toString(lookalike.codePoint());
      final String text = "a" + format + "&" + format + "b";

      Assertions.assertSame(text, SYMBOLS.normalize(text), lookalike.name());
      Assertions.assertEquals("a " + format + "& b", normalize("a " + format + "& b"));
      Assertions.assertEquals("a and " + format + "b", normalize("a & " + format + "b"));
    }
  }

  @Test
  void testSupplementaryNeighbors() {
    final AlignedText aligned = SYMBOLS.normalizeAligned("\uD835\uDC00 & \uD835\uDC01");

    Assertions.assertEquals("\uD835\uDC00 and \uD835\uDC01", aligned.normalizedString());
    Assertions.assertEquals(new Span(3, 4), aligned.toOriginalSpan(3, 6));
    Assertions.assertEquals(new Span(7, 9), aligned.toNormalizedSpan(5, 7));
    Assertions.assertEquals("\uD800 and \uDC00", normalize("\uD800 & \uDC00"));
    Assertions.assertEquals("\uD835\uDC00&", normalize("\uD835\uDC00&"));
    Assertions.assertEquals("&\uDC00", normalize("&\uDC00"));
  }

  @Test
  void testAlignmentAtTheEdgesOfTheWords() {
    final AlignedText aligned = SYMBOLS.normalizeAligned("& x &");

    Assertions.assertEquals("and x and", aligned.normalizedString());
    Assertions.assertEquals(new Span(0, 1), aligned.toOriginalSpan(1, 2));
    Assertions.assertEquals(new Span(0, 5), aligned.toOriginalSpan(0, 9));
    Assertions.assertEquals(new Span(4, 5), aligned.toOriginalSpan(7, 9));
    Assertions.assertEquals(new Span(1, 1), aligned.toOriginalSpan(3, 3));
    Assertions.assertEquals(new Span(5, 5), aligned.toOriginalSpan(9, 9));
    Assertions.assertEquals(new Span(0, 3), aligned.toNormalizedSpan(0, 1));
    Assertions.assertEquals(new Span(4, 5), aligned.toNormalizedSpan(2, 3));
    Assertions.assertEquals(new Span(6, 9), aligned.toNormalizedSpan(4, 5));
  }

  @Test
  void testWordsMapBackThroughOtherAlignedSteps() {
    final OffsetAwareNormalizer pipeline = TextNormalizer.builder()
        .whitespace()
        .with(SYMBOLS)
        .fullCaseFold()
        .buildAligned();

    final AlignedText aligned = pipeline.normalizeAligned("Stra\u00DFe\u3000\u3000&\tCo");

    Assertions.assertEquals("strasse and co", aligned.normalizedString());
    Assertions.assertEquals(new Span(8, 9), aligned.toOriginalSpan(8, 11));
    Assertions.assertEquals(new Span(8, 11), aligned.toNormalizedSpan(8, 9));
    Assertions.assertEquals(new Span(10, 12), aligned.toOriginalSpan(12, 14));
  }

  @Test
  void testCharSequenceViews() {
    final CharBuffer buffer = CharBuffer.wrap("x& y");
    buffer.position(1);

    Assertions.assertEquals("and y", SYMBOLS.normalize(buffer).toString());
    Assertions.assertEquals("and y", SYMBOLS.normalizeAligned(buffer).normalizedString());
    Assertions.assertEquals(1, buffer.position());
    final StringBuilder unchanged = new StringBuilder("R&D");
    Assertions.assertSame(unchanged, SYMBOLS.normalize(unchanged));
  }

  @Test
  void testListMarkersAreSymbolsToo() {
    Assertions.assertEquals("plus milk\nplus eggs", normalize("+ milk\n+ eggs"));
  }

  @Test
  void testLongInput() {
    final String text = "R&D & QA ".repeat(20_000);
    final AlignedText aligned = SYMBOLS.normalizeAligned(text);

    Assertions.assertEquals("R&D and QA ".repeat(20_000), aligned.normalizedString());
    Assertions.assertEquals(new Span(179_995, 179_996), aligned.toOriginalSpan(219_993, 219_996));
  }

  @Test
  void testSerializationRestoresTheSharedInstance() throws IOException, ClassNotFoundException {
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream output = new ObjectOutputStream(bytes)) {
      output.writeObject(SYMBOLS);
    }
    try (ObjectInputStream input = new ObjectInputStream(
        new ByteArrayInputStream(bytes.toByteArray()))) {
      Assertions.assertSame(SYMBOLS, input.readObject());
    }
  }

  @Test
  void testRejectsNull() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> SYMBOLS.normalize(null));
    Assertions.assertThrows(IllegalArgumentException.class, () -> SYMBOLS.normalizeAligned(null));
  }
}
