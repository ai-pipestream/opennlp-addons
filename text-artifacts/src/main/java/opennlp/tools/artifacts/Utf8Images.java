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

/**
 * The UTF-8 rules both mojibake scans apply to single-byte images of UTF-8 bytes: the
 * sequences <a href="https://www.rfc-editor.org/rfc/rfc3629#section-3">RFC 3629, section
 * 3</a> allows, and the test for a single sequence image that follows a word.
 *
 * <p>A single sequence image right after a letter or digit often occurs by chance: a word
 * that ends in an accented letter, followed by a quote, dash, ellipsis or no-break space,
 * as in {@code JOS\u00C9\u201D} or {@code caf\u00E9\u00A0\u00BB}. Such an image is
 * mojibake only when it looks like the mojibake of a lower-case word, an upper-case image
 * right after a lower-case letter as in {@code caf\u00C3\u00A9}, or when it decodes to a
 * character that mojibake of European text is usually made of.</p>
 */
final class Utf8Images {

  private Utf8Images() {
  }

  /**
   * Counts the continuation bytes a UTF-8 lead byte needs.
   *
   * @param lead The byte, or a negative value.
   * @return 1 to 3, or 0 when the byte cannot lead a multibyte sequence.
   */
  static int continuations(int lead) {
    if (lead >= 0xC2 && lead <= 0xDF) {
      return 1;
    }
    if (lead >= 0xE0 && lead <= 0xEF) {
      return 2;
    }
    if (lead >= 0xF0 && lead <= 0xF4) {
      return 3;
    }
    return 0;
  }

  /**
   * Tests for a UTF-8 continuation byte.
   *
   * @param b The byte, or a negative value.
   * @return {@code true} from 0x80 through 0xBF.
   */
  static boolean isContinuation(int b) {
    return b >= 0x80 && b <= 0xBF;
  }

  /**
   * Applies the second-byte ranges of RFC 3629 that rule out overlong forms, surrogates
   * and values past U+10FFFF before the sequence is complete.
   *
   * @param lead The lead byte.
   * @param second The first continuation byte.
   * @return {@code true} if the pair may start a well-formed sequence.
   */
  static boolean secondByteAllowed(int lead, int second) {
    return switch (lead) {
      case 0xE0 -> second >= 0xA0;
      case 0xED -> second <= 0x9F;
      case 0xF0 -> second >= 0x90;
      case 0xF4 -> second <= 0x8F;
      default -> true;
    };
  }

  /**
   * Appends the payload bits of a continuation byte to a partly decoded value.
   *
   * @param partial The bits of the lead and the earlier continuation bytes.
   * @param continuation The continuation byte.
   * @return The bits with the continuation byte appended.
   */
  static int append(int partial, int continuation) {
    return (partial << 6) | (continuation & 0x3F);
  }

  /**
   * Returns the payload bits of a lead byte.
   *
   * @param lead The lead byte.
   * @param continuations The continuation count of the lead.
   * @return The bits the lead contributes to the scalar value.
   */
  static int leadBits(int lead, int continuations) {
    return lead & (0x3F >> continuations);
  }

  /**
   * Tests a decoded value against the range of its sequence length, which rules out
   * overlong forms, surrogates and values past U+10FFFF.
   *
   * @param continuations The continuation count of the sequence.
   * @param scalar The decoded value.
   * @return {@code true} for a scalar value the sequence length is meant for.
   */
  static boolean isScalar(int continuations, int scalar) {
    final int min = continuations == 1 ? 0x80 : continuations == 2 ? 0x800 : 0x10000;
    final int max = continuations == 1 ? 0x7FF : continuations == 2 ? 0xFFFF : 0x10FFFF;
    return scalar >= min && scalar <= max && (scalar < 0xD800 || scalar > 0xDFFF);
  }

  /**
   * Tests whether a run that holds one sequence image is mojibake.
   *
   * <p>The run is mojibake at the start of the text, after a character that is not a
   * letter or digit, and for a four-byte sequence. After a letter or digit, a 2-byte
   * sequence is mojibake when the lead image is an upper-case letter right after a
   * lower-case letter, or when it decodes to U+0080 to U+017F (Latin-1 Supplement and
   * Latin Extended-A) or U+0380 to U+047F (Greek and the basic Cyrillic letters); a 3-byte
   * sequence is mojibake when it decodes to U+1E00 to U+1EFF (Latin Extended Additional,
   * the Vietnamese letters), U+2000 to U+303F (punctuation, symbols and CJK punctuation)
   * or U+E000 to U+FFFF (private use, presentation forms such as the fi ligature, the byte
   * order mark and U+FFFD).</p>
   *
   * @param text The text.
   * @param start The index of the lead image.
   * @param continuations The continuation count of the sequence.
   * @param scalar The decoded scalar value.
   * @return {@code true} if the run is mojibake.
   */
  static boolean acceptsSingle(CharSequence text, int start, int continuations,
      int scalar) {
    if (continuations == 3 || start == 0) {
      return true;
    }
    final int before = Character.codePointBefore(text, start);
    if (!Character.isLetterOrDigit(before)) {
      return true;
    }
    if (continuations == 1) {
      return (Character.isLowerCase(before) && Character.isUpperCase(text.charAt(start)))
          || (scalar >= 0x80 && scalar <= 0x17F) || (scalar >= 0x380 && scalar <= 0x47F);
    }
    return (scalar >= 0x1E00 && scalar <= 0x1EFF) || (scalar >= 0x2000 && scalar <= 0x303F)
        || scalar >= 0xE000;
  }
}
