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

/**
 * Finds the core of a whitespace-delimited token: the region left once surrounding
 * punctuation is trimmed from both ends. The scorer examines cores and the document
 * statistics measure word length on them, so both share this definition.
 */
final class WordCore {

  private WordCore() {
  }

  /**
   * Finds where the core of a token starts.
   *
   * @param text The text.
   * @param from The token start.
   * @param to The exclusive token end.
   * @return The first index that does not start a surrounding punctuation code point,
   *         or {@code to} when the token is punctuation throughout.
   */
  static int start(CharSequence text, int from, int to) {
    int i = from;
    while (i < to) {
      final int codePoint = Character.codePointAt(text, i);
      if (!isSurroundingPunctuation(codePoint)) {
        break;
      }
      i += Character.charCount(codePoint);
    }
    return i;
  }

  /**
   * Finds where the core of a token ends.
   *
   * @param text The text.
   * @param from The core start, as {@link #start(CharSequence, int, int)} returned it.
   * @param to The exclusive token end.
   * @return The exclusive core end, equal to {@code from} for an empty core.
   */
  static int end(CharSequence text, int from, int to) {
    int i = to;
    while (i > from) {
      final int codePoint = Character.codePointBefore(text, i);
      if (!isSurroundingPunctuation(codePoint)) {
        break;
      }
      i -= Character.charCount(codePoint);
    }
    return i;
  }

  /**
   * Whether the code point is punctuation that surrounds words. In ASCII these are the
   * sentence marks, quotes and brackets, deliberately excluding the base64 alphabet's
   * {@code +}, {@code /}, and {@code =}. Outside ASCII, which no base64 character is,
   * every opening, closing, quote and other punctuation code point counts, such as
   * curly quotes, guillemets, CJK corner brackets, the horizontal ellipsis or the
   * Brahmi danda.
   *
   * @param codePoint The code point.
   * @return {@code true} for surrounding punctuation.
   */
  static boolean isSurroundingPunctuation(int codePoint) {
    if (codePoint <= 0x7F) {
      return codePoint == '.' || codePoint == ',' || codePoint == ';' || codePoint == ':'
          || codePoint == '!' || codePoint == '?' || codePoint == '"' || codePoint == '\''
          || codePoint == '(' || codePoint == ')' || codePoint == '[' || codePoint == ']'
          || codePoint == '{' || codePoint == '}';
    }
    return switch (Character.getType(codePoint)) {
      case Character.START_PUNCTUATION, Character.END_PUNCTUATION,
           Character.INITIAL_QUOTE_PUNCTUATION, Character.FINAL_QUOTE_PUNCTUATION,
           Character.OTHER_PUNCTUATION -> true;
      default -> false;
    };
  }
}
