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

package opennlp.tools.normalizer.url;

import opennlp.tools.util.normalizer.CodePointSet;

/**
 * Finds email addresses in text for {@link BoundedUrlCharSequenceNormalizer}. An address is a
 * maximal run of the local-part set {@code [-+_.0-9A-Za-z]} with a left neighbor outside that
 * set, an {@code @}, and a domain run out of {@code [-.0-9A-Za-z]} that does not start with a
 * dot and spans at least two chars.
 *
 * <p>The internationalized scan adds every non-ASCII letter, digit and combining mark to the
 * local part and to the domain, as an address of
 * <a href="https://www.rfc-editor.org/rfc/rfc6531">RFC 6531</a> with a U-label domain of
 * <a href="https://www.rfc-editor.org/rfc/rfc5890">RFC 5890</a> may use them. In the domain
 * the full stop characters U+3002, U+FF0E and U+FF61, which
 * <a href="https://www.rfc-editor.org/rfc/rfc3490#section-3.1">RFC 3490</a> defines as label
 * separators, separate labels like U+002E; after the last label they are left in the text.
 * The domain must span at least 2 code points.</p>
 */
final class MailAddressScan {

  /** The ASCII letters and digits. */
  static final CodePointSet ASCII_ALNUM = CodePointSet.ofRange('0', '9')
      .union(CodePointSet.ofRange('A', 'Z'))
      .union(CodePointSet.ofRange('a', 'z'));

  /** The mail local-part set, also the left-neighbor exclusion set: {@code [-+_.0-9A-Za-z]}. */
  private static final CodePointSet MAIL_LOCAL =
      ASCII_ALNUM.union(CodePointSet.of('-', '+', '_', '.'));

  /** The set a domain may start with: {@code [-0-9A-Za-z]}. */
  private static final CodePointSet MAIL_DOMAIN_START = ASCII_ALNUM.union(CodePointSet.of('-'));

  /** The set a domain continues with: {@code [-.0-9A-Za-z]}. */
  private static final CodePointSet MAIL_DOMAIN = MAIL_DOMAIN_START.union(CodePointSet.of('.'));

  /** The full stop characters other than U+002E that separate internationalized domain labels. */
  private static final CodePointSet IDN_FULL_STOPS = CodePointSet.of('\u3002', '\uFF0E', '\uFF61');

  private static final char AT = '@';
  private static final int MIN_DOMAIN_LENGTH = 2;

  private MailAddressScan() {
  }

  /**
   * Finds the end of an email address that starts at an index.
   *
   * @param text The text to look into. Must not be {@code null}.
   * @param start The index the address must start at, inside the text.
   * @param internationalized Whether non-ASCII letters, digits and marks belong to addresses.
   * @return The exclusive end of the address, or {@code -1} if none starts there.
   */
  static int matchEnd(CharSequence text, int start, boolean internationalized) {
    return internationalized ? matchInternationalizedEnd(text, start) : matchEnd(text, start);
  }

  /**
   * Finds the end of an ASCII email address that starts at an index.
   *
   * @param text The text to look into. Must not be {@code null}.
   * @param start The index the address must start at, inside the text.
   * @return The exclusive end of the address, or {@code -1} if none starts there.
   */
  private static int matchEnd(CharSequence text, int start) {
    if (start > 0 && MAIL_LOCAL.contains(text.charAt(start - 1))) {
      return -1;
    }
    if (!MAIL_LOCAL.contains(text.charAt(start))) {
      return -1;
    }
    final int length = text.length();
    int at = start + 1;
    while (at < length && MAIL_LOCAL.contains(text.charAt(at))) {
      at++;
    }
    if (at >= length || text.charAt(at) != AT) {
      return -1;
    }
    final int domainStart = at + 1;
    if (domainStart >= length || !MAIL_DOMAIN_START.contains(text.charAt(domainStart))) {
      return -1;
    }
    int end = domainStart + 1;
    while (end < length && MAIL_DOMAIN.contains(text.charAt(end))) {
      end++;
    }
    if (end - domainStart < MIN_DOMAIN_LENGTH) {
      return -1;
    }
    return end;
  }

  /**
   * Finds the end of an internationalized email address that starts at an index.
   *
   * @param text The text to look into. Must not be {@code null}.
   * @param start The index the address must start at, inside the text.
   * @return The exclusive end of the address, or {@code -1} if none starts there.
   */
  private static int matchInternationalizedEnd(CharSequence text, int start) {
    if (start > 0 && isLocal(Character.codePointBefore(text, start))) {
      return -1;
    }
    final int length = text.length();
    int at = start;
    while (at < length) {
      final int codePoint = Character.codePointAt(text, at);
      if (!isLocal(codePoint)) {
        break;
      }
      at += Character.charCount(codePoint);
    }
    if (at == start || at >= length || text.charAt(at) != AT) {
      return -1;
    }
    final int domainStart = at + 1;
    if (domainStart >= length) {
      return -1;
    }
    final int first = Character.codePointAt(text, domainStart);
    if (!(first < 0x80 ? MAIL_DOMAIN_START.contains(first) : isInternational(first))) {
      return -1;
    }
    int end = domainStart + Character.charCount(first);
    int codePoints = 1;
    int trailingStops = 0;
    while (end < length) {
      final int codePoint = Character.codePointAt(text, end);
      if (IDN_FULL_STOPS.contains(codePoint)) {
        trailingStops++;
      } else if (codePoint < 0x80 ? MAIL_DOMAIN.contains(codePoint) : isInternational(codePoint)) {
        trailingStops = 0;
      } else {
        break;
      }
      end += Character.charCount(codePoint);
      codePoints++;
    }
    // Each full stop is one char, and the ones that end the domain go back to the text.
    end -= trailingStops;
    codePoints -= trailingStops;
    return codePoints < MIN_DOMAIN_LENGTH ? -1 : end;
  }

  private static boolean isLocal(int codePoint) {
    return codePoint < 0x80 ? MAIL_LOCAL.contains(codePoint) : isInternational(codePoint);
  }

  /**
   * Tests whether a non-ASCII code point may appear in an internationalized address.
   *
   * @param codePoint A code point at or above U+0080.
   * @return {@code true} for a letter, a digit or a combining mark.
   */
  private static boolean isInternational(int codePoint) {
    if (Character.isLetterOrDigit(codePoint)) {
      return true;
    }
    final int type = Character.getType(codePoint);
    return type == Character.NON_SPACING_MARK || type == Character.COMBINING_SPACING_MARK
        || type == Character.ENCLOSING_MARK;
  }
}
