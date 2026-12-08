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

/** The English words for the symbols this module maps. */
final class SymbolWords {

  /** U+FE0E VARIATION SELECTOR-15, which asks for the text presentation of a symbol. */
  private static final char TEXT_PRESENTATION = '\uFE0E';

  /** U+FE0F VARIATION SELECTOR-16, which asks for the emoji presentation of a symbol. */
  private static final char EMOJI_PRESENTATION = '\uFE0F';

  private SymbolWords() {
  }

  /**
   * Finds the word for one symbol. The fullwidth and small forms of {@code &}, {@code +},
   * {@code @} and {@code %} map to the same words. Currency symbols are not mapped.
   *
   * @param codePoint The code point.
   * @return The word, or {@code null} when the code point is not a mapped symbol.
   */
  static String wordFor(int codePoint) {
    return switch (codePoint) {
      case '&', '\uFF06', '\uFE60' -> "and";
      case '+', '\uFF0B', '\uFE62' -> "plus";
      case '@', '\uFF20', '\uFE6B' -> "at";
      case '%', '\uFF05', '\uFE6A' -> "percent";
      case '\u00A7' -> "section";
      case '\u00B6' -> "paragraph";
      case '\u00B0' -> "degree";
      case '\u00A9' -> "copyright";
      case '\u00AE' -> "registered";
      case '\u2122' -> "trademark";
      default -> null;
    };
  }

  /**
   * Finds the end of a symbol, which includes one presentation selector ({@code U+FE0E} or
   * {@code U+FE0F}) right after the symbol's code point. Emoji keyboards write the
   * copyright, registered and trademark signs with {@code U+FE0F}.
   *
   * @param text The text.
   * @param afterCodePoint The offset right after the symbol's code point.
   * @return {@code afterCodePoint + 1} when a presentation selector follows, otherwise
   *     {@code afterCodePoint}.
   */
  static int symbolEnd(CharSequence text, int afterCodePoint) {
    if (afterCodePoint < text.length()) {
      final char next = text.charAt(afterCodePoint);
      if (next == TEXT_PRESENTATION || next == EMOJI_PRESENTATION) {
        return afterCodePoint + 1;
      }
    }
    return afterCodePoint;
  }
}
