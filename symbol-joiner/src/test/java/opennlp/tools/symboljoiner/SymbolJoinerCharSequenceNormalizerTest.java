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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Tests exact symbol mappings, input preservation, and serialization. */
public class SymbolJoinerCharSequenceNormalizerTest {

  /** Shared normalizer under test. */
  private static final SymbolJoinerCharSequenceNormalizer NORMALIZER =
      SymbolJoinerCharSequenceNormalizer.getInstance();

  /**
   * Applies each supported mapping to immutable strings, mutable text, and buffer views.
   *
   * @param symbol The supported symbol.
   * @param word The English replacement.
   */
  @ParameterizedTest
  @CsvSource({
      "&, and",
      "+, plus",
      "@, at",
      "%, percent",
      "§, section",
      "¶, paragraph",
      "°, degree",
      "©, copyright",
      "®, registered",
      "™, trademark"})
  void testWholeTokenSymbolsSpellOut(String symbol, String word) {
    assertEquals(word, NORMALIZER.normalize(symbol).toString());
    assertEquals(word, NORMALIZER.normalize(new StringBuilder(symbol)).toString());
    final CharBuffer buffer = CharBuffer.wrap("x" + symbol + "y");
    buffer.position(1).limit(2);
    assertEquals(word, NORMALIZER.normalize(buffer).toString());
    assertEquals(1, buffer.position());
    assertEquals(2, buffer.limit());
    assertSame(word, NORMALIZER.normalize(word));
  }

  /**
   * Maps the fullwidth and small compatibility forms of the ASCII symbols like the symbols
   * themselves.
   *
   * @param symbol The compatibility form.
   * @param word The English replacement.
   */
  @ParameterizedTest
  @CsvSource({
      "\uFF06, and",      // U+FF06 FULLWIDTH AMPERSAND
      "\uFE60, and",      // U+FE60 SMALL AMPERSAND
      "\uFF0B, plus",     // U+FF0B FULLWIDTH PLUS SIGN
      "\uFE62, plus",     // U+FE62 SMALL PLUS SIGN
      "\uFF20, at",       // U+FF20 FULLWIDTH COMMERCIAL AT
      "\uFE6B, at",       // U+FE6B SMALL COMMERCIAL AT
      "\uFF05, percent",  // U+FF05 FULLWIDTH PERCENT SIGN
      "\uFE6A, percent"}) // U+FE6A SMALL PERCENT SIGN
  void testCompatibilityFormsSpellOut(String symbol, String word) {
    assertEquals(word, NORMALIZER.normalize(symbol).toString());
  }

  /**
   * Maps a symbol followed by a presentation selector like the symbol itself. Emoji
   * keyboards write the copyright, registered and trademark signs with U+FE0F.
   *
   * @param symbol The symbol and its selector.
   * @param word The English replacement.
   */
  @ParameterizedTest
  @CsvSource({
      "\u00A9\uFE0F, copyright",   // U+FE0F VARIATION SELECTOR-16, emoji presentation
      "\u00AE\uFE0F, registered",
      "\u2122\uFE0F, trademark",
      "\u00A9\uFE0E, copyright",   // U+FE0E VARIATION SELECTOR-15, text presentation
      "\u2122\uFE0E, trademark",
      "&\uFE0F, and",
      "\uFF06\uFE0F, and"})
  void testPresentationSelectorBelongsToTheSymbol(String symbol, String word) {
    assertEquals(word, NORMALIZER.normalize(symbol).toString());
    assertEquals(word, NORMALIZER.normalize(new StringBuilder(symbol)).toString());
    final ConversionCountingText input = new ConversionCountingText(symbol);
    assertEquals(word, NORMALIZER.normalize(input).toString());
    assertEquals(0, input.conversions);
  }

  /**
   * Maps each symbol of the table with and without an emoji presentation selector.
   *
   * @param symbol The symbol.
   * @param word The English replacement.
   */
  @ParameterizedTest
  @MethodSource("opennlp.tools.symboljoiner.SymbolWordsTest#mappedSymbols")
  void testEveryMappedSymbolSpellsOut(String symbol, String word) {
    assertSame(word, NORMALIZER.normalize(symbol));
    assertSame(word, NORMALIZER.normalize(symbol + "\uFE0F"));
    final String repeated = symbol + symbol;
    assertSame(repeated, NORMALIZER.normalize(repeated));
  }

  /**
   * Does not expand embedded symbols, padded input, variants, or unsupported forms.
   *
   * @param token The input to preserve.
   */
  @ParameterizedTest
  @ValueSource(strings = {"R&D", "AT&T", "TSR®", "&&", "& ", " &", "(R)", "(TM)", "(C)",
      "\u20AC", "$", "\u00A3", "&\u0301", "\u2122 ", "\u00A0&",
      "\u200B&", "&\u200D", "\u2211", "\u2030", "\u2117", "\u2120", "\u2103", "\u214B",
      "\uD83D\uDE74", "\u00BA", "\u02DA",
      "\u00A9\uFE0F\uFE0F", "\uFE0F\u00A9", "\uFE0F", "\u00A9\uFE00", "&\u20E3",
      "\u00A9\uFE0F ", "\u00A9\u200D\uFE0F", "\u00AE\uDB40\uDD00", "\uD800", "\uDC00",
      "&\uD800", "\uDBFF\uDFFF"})
  void testEmbeddedSymbolsAreLeftAlone(String token) {
    assertSame(token, NORMALIZER.normalize(token));
    final CharBuffer buffer = CharBuffer.wrap(token);
    assertSame(buffer, NORMALIZER.normalize(buffer));
    assertEquals(0, buffer.position());
    assertEquals(token.length(), buffer.limit());
  }

  /**
   * Returns the supplied object when there is no mapping.
   *
   * @param text The input to preserve.
   */
  @ParameterizedTest
  @ValueSource(strings = {"and", "court", "", "😀"})
  void testNonSymbolTextsReturnUnchangedWithoutCopying(String text) {
    assertSame(text, NORMALIZER.normalize(text));
    final StringBuilder mutable = new StringBuilder(text);
    assertSame(mutable, NORMALIZER.normalize(mutable));
  }

  /**
   * Checks symbols without converting the supplied CharSequence to a String.
   *
   * @param text The source text.
   */
  @ParameterizedTest
  @ValueSource(strings = {"&", "+", "§", "™", "R&D", " &", "& ", "", "😀"})
  void testDoesNotMaterializeInput(String text) {
    final ConversionCountingText input = new ConversionCountingText(text);
    NORMALIZER.normalize(input);
    assertEquals(0, input.conversions);
  }

  /**
   * Deserialization returns the shared normalizer instance.
   *
   * @throws IOException Thrown if serialization fails.
   * @throws ClassNotFoundException Thrown if the serialized type cannot be loaded.
   */
  @Test
  void testSerializationPreservesSharedInstance() throws IOException, ClassNotFoundException {
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream output = new ObjectOutputStream(bytes)) {
      output.writeObject(NORMALIZER);
    }
    try (ObjectInputStream input = new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
      assertSame(NORMALIZER, input.readObject());
    }
  }

  /** Rejects missing input using the public normalizer exception convention. */
  @Test
  void testNullIsRejected() {
    final IllegalArgumentException error =
        assertThrows(IllegalArgumentException.class, () -> NORMALIZER.normalize(null));
    assertEquals("text must not be null", error.getMessage());
  }

  /** CharSequence that counts valid conversions to an immutable String. */
  private static final class ConversionCountingText implements CharSequence {

    private final String text;
    private int conversions;

    /**
     * Wraps source text for conversion counting.
     *
     * @param text The source text.
     */
    private ConversionCountingText(String text) {
      this.text = text;
    }

    /** {@inheritDoc} */
    @Override
    public int length() {
      return text.length();
    }

    /** {@inheritDoc} */
    @Override
    public char charAt(int index) {
      return text.charAt(index);
    }

    /** {@inheritDoc} */
    @Override
    public CharSequence subSequence(int start, int end) {
      return text.subSequence(start, end);
    }

    /** {@inheritDoc} */
    @Override
    public String toString() {
      conversions++;
      return text;
    }
  }
}
