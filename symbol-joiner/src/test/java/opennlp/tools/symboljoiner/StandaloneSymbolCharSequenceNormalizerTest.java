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

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.TextNormalizer;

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
  })
  void testStandaloneSymbolsBecomeWords(String text, String expected) {
    Assertions.assertEquals(expected, normalize(text));
  }

  @Test
  void testAnyUnicodeWhitespaceSeparatesASymbol() {
    Assertions.assertEquals("a\u00A0and\u2003b", normalize("a\u00A0\uFF06\u2003b"));
    Assertions.assertEquals("x\tat\ny", normalize("x\t@\ny"));
    Assertions.assertEquals("1\u3000plus\u20282", normalize("1\u3000\uFE62\u20282"));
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
