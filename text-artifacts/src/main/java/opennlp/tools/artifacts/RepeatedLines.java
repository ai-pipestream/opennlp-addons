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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * Finds lines that recur in a document: the running headers, footers and page labels that
 * text extracted from paged documents carries once per page.
 *
 * <p>This follows the duplicate-line rule of the Gopher quality filters (Rae et al. 2021)
 * and reports the lines themselves. A line ends at a mandatory break of UAX #14. Lines are
 * compared after trimming {@code White_Space} at both ends, with every inner run of
 * {@code White_Space} read as one space and every run of decimal digits (general category
 * Nd) read as one digit, so {@code Page 3 of 12} and {@code Page 4 of  12} are the same
 * line. Only lines with an alphabetic code point take part: a line of digits and
 * punctuation, such as a table cell, a bare page number or a list marker, would otherwise
 * match every other such line once digits are folded.</p>
 */
final class RepeatedLines {

  /**
   * Starts a two-character escape in a comparison key: the marker and {@code d} stand for
   * a digit run, and two markers for a literal marker character.
   */
  private static final char MARKER = 0;

  /** The last unit of a key: a whitespace run, a digit run or another code point. */
  private static final int SPACE = 0;
  private static final int DIGITS = 1;
  private static final int CHARACTER = 2;

  private RepeatedLines() {
  }

  /**
   * Reports every occurrence of every line that occurs at least {@code minOccurrences}
   * times.
   *
   * @param text The text to scan.
   * @param minOccurrences The number of occurrences that makes a line repeated, at least 2.
   * @param type The artifact type to report.
   * @return The trimmed lines, in text order.
   */
  static List<TextArtifact> scan(CharSequence text, int minOccurrences, String type) {
    final Map<String, List<Span>> groups = new HashMap<>();
    final int length = text.length();
    int start = 0;
    while (start <= length) {
      int end = start;
      while (end < length && !isLineBreak(text.charAt(end))) {
        end++;
      }
      addLine(text, start, end, groups);
      start = end + 1;
    }
    final List<TextArtifact> found = new ArrayList<>();
    for (final List<Span> lines : groups.values()) {
      if (lines.size() >= minOccurrences) {
        for (final Span line : lines) {
          found.add(new TextArtifact(line, type));
        }
      }
    }
    found.sort(Comparator.comparingInt(artifact -> artifact.span().getStart()));
    return found;
  }

  /**
   * Trims one line and files it under its comparison key when it has a letter.
   *
   * @param text The text.
   * @param from The line start.
   * @param to The exclusive line end.
   * @param groups The lines by comparison key.
   */
  private static void addLine(CharSequence text, int from, int to, Map<String, List<Span>> groups) {
    int start = from;
    int end = to;
    while (start < end && StringUtil.isUnicodeWhitespace(text.charAt(start))) {
      start++;
    }
    while (end > start && StringUtil.isUnicodeWhitespace(text.charAt(end - 1))) {
      end--;
    }
    final StringBuilder key = new StringBuilder(end - start);
    boolean alphabetic = false;
    int last = CHARACTER;
    int i = start;
    while (i < end) {
      final int codePoint = Character.codePointAt(text, i);
      i += Character.charCount(codePoint);
      if (StringUtil.isUnicodeWhitespace(codePoint)) {
        if (last != SPACE) {
          key.append(' ');
        }
        last = SPACE;
      } else if (Character.getType(codePoint) == Character.DECIMAL_DIGIT_NUMBER) {
        if (last != DIGITS) {
          key.append(MARKER).append('d');
        }
        last = DIGITS;
      } else {
        alphabetic |= Character.isAlphabetic(codePoint);
        if (codePoint == MARKER) {
          key.append(MARKER);
        }
        key.appendCodePoint(codePoint);
        last = CHARACTER;
      }
    }
    if (alphabetic) {
      groups.computeIfAbsent(key.toString(), k -> new ArrayList<>()).add(new Span(start, end));
    }
  }

  /**
   * Tests for a mandatory line break of UAX #14: classes BK, CR, LF and NL.
   *
   * @param c The character.
   * @return {@code true} for a line break.
   */
  private static boolean isLineBreak(char c) {
    return c == '\n' || c == 0x0B || c == '\f' || c == '\r' || c == 0x85 || c == 0x2028
        || c == 0x2029;
  }
}
