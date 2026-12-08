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

import opennlp.tools.util.StringUtil;

/**
 * Recognizes token cores shaped like a URL or an e-mail address, whose random-looking
 * paths and local parts are not damaged text.
 *
 * <p>A core may be enclosed in angle brackets, the delimiters RFC 3986 Appendix C
 * recommends. It is an address when it is:</p>
 * <ul>
 *   <li>an RFC 3986 scheme, {@code ://} and at least one more character;</li>
 *   <li>{@code www.}, in any case, and at least one more character; or</li>
 *   <li>an RFC 5322 dot-atom local part, optionally after {@code mailto:}, a single
 *       {@code @} and a domain of two or more labels of letters, digits, combining marks
 *       and hyphens. As RFC 6531 allows, any non-ASCII character may appear in the local
 *       part, and as internationalized domain names allow, labels may use any script.</li>
 * </ul>
 */
final class Addresses {

  private static final String MAILTO = "mailto:";
  private static final String WWW = "www.";
  private static final String HIERARCHICAL = "://";

  /** The RFC 5322 {@code atext} characters besides ASCII letters and digits. */
  private static final String ATEXT_SYMBOLS = "!#$%&'*+-/=?^_`{|}~";

  private Addresses() {
  }

  /**
   * Tests whether a core is a URL or an e-mail address.
   *
   * @param text The text.
   * @param from The core start.
   * @param to The exclusive core end.
   * @return {@code true} for an address.
   */
  static boolean isAddress(CharSequence text, int from, int to) {
    int start = from;
    int end = to;
    if (end - start >= 2 && text.charAt(start) == '<' && text.charAt(end - 1) == '>') {
      start++;
      end--;
    }
    return isUrl(text, start, end) || isEmail(text, start, end);
  }

  /**
   * Tests for a scheme followed by {@code ://}, or a {@code www.} prefix, and a remainder.
   *
   * @param text The text.
   * @param from The candidate start.
   * @param to The exclusive candidate end.
   * @return {@code true} for a URL.
   */
  private static boolean isUrl(CharSequence text, int from, int to) {
    if (startsWithIgnoreCase(text, from, to, WWW)) {
      return to - from > WWW.length();
    }
    if (from >= to || !StringUtil.isAsciiLetter(text.charAt(from))) {
      return false;
    }
    int i = from + 1;
    while (i < to && isSchemeChar(text.charAt(i))) {
      i++;
    }
    return startsWithIgnoreCase(text, i, to, HIERARCHICAL) && to - i > HIERARCHICAL.length();
  }

  /**
   * Tests for a dot-atom local part, one {@code @} and a dotted domain.
   *
   * @param text The text.
   * @param from The candidate start.
   * @param to The exclusive candidate end.
   * @return {@code true} for an e-mail address.
   */
  private static boolean isEmail(CharSequence text, int from, int to) {
    int start = from;
    if (startsWithIgnoreCase(text, start, to, MAILTO)) {
      start += MAILTO.length();
    }
    int at = -1;
    for (int i = start; i < to; i++) {
      if (text.charAt(i) == '@') {
        if (at >= 0) {
          return false;
        }
        at = i;
      }
    }
    return at > start && isDotAtom(text, start, at) && isDomain(text, at + 1, to);
  }

  /**
   * Tests for {@code atext} runs separated by single dots, where {@code atext} includes
   * all non-ASCII characters.
   *
   * @param text The text.
   * @param from The local part start.
   * @param to The exclusive local part end.
   * @return {@code true} for a dot-atom.
   */
  private static boolean isDotAtom(CharSequence text, int from, int to) {
    boolean afterDot = true;
    for (int i = from; i < to; i++) {
      final char c = text.charAt(i);
      if (c == '.') {
        if (afterDot) {
          return false;
        }
        afterDot = true;
      } else if (c > 0x7F || isAsciiLetterOrDigit(c) || ATEXT_SYMBOLS.indexOf(c) >= 0) {
        afterDot = false;
      } else {
        return false;
      }
    }
    return !afterDot;
  }

  /**
   * Tests for two or more non-empty labels of letters, digits, combining marks and
   * hyphens.
   *
   * @param text The text.
   * @param from The domain start.
   * @param to The exclusive domain end.
   * @return {@code true} for a dotted domain.
   */
  private static boolean isDomain(CharSequence text, int from, int to) {
    int labels = 0;
    int labelLength = 0;
    int i = from;
    while (i < to) {
      final int codePoint = Character.codePointAt(text, i);
      if (codePoint == '.') {
        if (labelLength == 0) {
          return false;
        }
        labels++;
        labelLength = 0;
      } else if (isLabelCodePoint(codePoint)) {
        labelLength++;
      } else {
        return false;
      }
      i += Character.charCount(codePoint);
    }
    return labelLength > 0 && labels >= 1;
  }

  /**
   * Tests for a domain label code point.
   *
   * @param codePoint The code point.
   * @return {@code true} for a hyphen, a letter, a digit or a combining mark.
   */
  private static boolean isLabelCodePoint(int codePoint) {
    if (codePoint <= 0x7F) {
      return isAsciiLetterOrDigit((char) codePoint) || codePoint == '-';
    }
    final int type = Character.getType(codePoint);
    return Character.isLetterOrDigit(codePoint) || type == Character.NON_SPACING_MARK
        || type == Character.COMBINING_SPACING_MARK || type == Character.ENCLOSING_MARK;
  }

  /**
   * Tests for an RFC 3986 scheme character after the first.
   *
   * @param c The character.
   * @return {@code true} for an ASCII letter, digit, {@code +}, {@code -} or {@code .}.
   */
  private static boolean isSchemeChar(char c) {
    return isAsciiLetterOrDigit(c) || c == '+' || c == '-' || c == '.';
  }

  /**
   * Tests for an ASCII letter or digit.
   *
   * @param c The character.
   * @return {@code true} for {@code A-Z}, {@code a-z} or {@code 0-9}.
   */
  private static boolean isAsciiLetterOrDigit(char c) {
    return StringUtil.isAsciiLetter(c) || StringUtil.isAsciiDigit(c);
  }

  /**
   * Tests for an ASCII prefix, ignoring ASCII case.
   *
   * @param text The text.
   * @param from The region start.
   * @param to The exclusive region end.
   * @param prefix The lowercase ASCII prefix.
   * @return {@code true} if the region starts with {@code prefix}.
   */
  private static boolean startsWithIgnoreCase(CharSequence text, int from, int to, String prefix) {
    if (to - from < prefix.length()) {
      return false;
    }
    for (int i = 0; i < prefix.length(); i++) {
      final char c = text.charAt(from + i);
      final char lower = prefix.charAt(i);
      if (c != lower && !(StringUtil.isAsciiLowerCase(lower) && c == lower - ('a' - 'A'))) {
        return false;
      }
    }
    return true;
  }
}
