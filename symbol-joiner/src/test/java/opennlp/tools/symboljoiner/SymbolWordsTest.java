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

import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/** Tests the shared table of symbols and words. */
class SymbolWordsTest {

  /**
   * {@return the mapped symbols and their words, written out independently of the table}
   * Other tests of the module read it as {@code SymbolWordsTest#mappedSymbols}.
   */
  static Stream<Arguments> mappedSymbols() {
    return Stream.of(
        Arguments.of("&", "and"),
        Arguments.of("\uFF06", "and"),       // FULLWIDTH AMPERSAND
        Arguments.of("\uFE60", "and"),       // SMALL AMPERSAND
        Arguments.of("+", "plus"),
        Arguments.of("\uFF0B", "plus"),      // FULLWIDTH PLUS SIGN
        Arguments.of("\uFE62", "plus"),      // SMALL PLUS SIGN
        Arguments.of("@", "at"),
        Arguments.of("\uFF20", "at"),        // FULLWIDTH COMMERCIAL AT
        Arguments.of("\uFE6B", "at"),        // SMALL COMMERCIAL AT
        Arguments.of("%", "percent"),
        Arguments.of("\uFF05", "percent"),   // FULLWIDTH PERCENT SIGN
        Arguments.of("\uFE6A", "percent"),   // SMALL PERCENT SIGN
        Arguments.of("\u00A7", "section"),
        Arguments.of("\u00B6", "paragraph"),
        Arguments.of("\u00B0", "degree"),
        Arguments.of("\u00A9", "copyright"),
        Arguments.of("\u00AE", "registered"),
        Arguments.of("\u2122", "trademark"));
  }

  @Test
  void testOnlyTheListedCodePointsHaveWords() {
    final Map<Integer, String> expected = new HashMap<>();
    mappedSymbols().forEach(arguments -> expected.put(
        ((String) arguments.get()[0]).codePointAt(0), (String) arguments.get()[1]));

    for (int codePoint = 0; codePoint <= Character.MAX_CODE_POINT; codePoint++) {
      final String word = SymbolWords.wordFor(codePoint);
      if (!Objects.equals(expected.get(codePoint), word)) {
        Assertions.fail("U+" + Integer.toHexString(codePoint) + " maps to " + word);
      }
    }
  }

  @ParameterizedTest
  @MethodSource("mappedSymbols")
  void testWordForAMappedSymbol(String symbol, String word) {
    Assertions.assertEquals(word, SymbolWords.wordFor(symbol.codePointAt(0)));
  }

  @Test
  void testSymbolEndTakesOnePresentationSelector() {
    Assertions.assertEquals(2, SymbolWords.symbolEnd("\u00A9\uFE0F", 1));
    Assertions.assertEquals(2, SymbolWords.symbolEnd("\u00A9\uFE0E", 1));
    Assertions.assertEquals(2, SymbolWords.symbolEnd("\u00A9\uFE0F\uFE0F", 1));
    Assertions.assertEquals(1, SymbolWords.symbolEnd("\u00A9", 1));
    Assertions.assertEquals(1, SymbolWords.symbolEnd("\u00A9\uFE00", 1));
    Assertions.assertEquals(1, SymbolWords.symbolEnd("\u00A9\u20E3", 1));
    Assertions.assertEquals(1, SymbolWords.symbolEnd("\u00A9 \uFE0F", 1));
  }
}
