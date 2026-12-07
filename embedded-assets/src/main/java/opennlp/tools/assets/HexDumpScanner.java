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

package opennlp.tools.assets;

import java.util.Arrays;

import opennlp.tools.util.StringUtil;

/**
 * Scans a hex dump: a run of hexadecimal byte pairs as programs print them and people
 * paste them.
 *
 * <p>Pairs may be written back to back ({@code 89504e47}), or separated by one space,
 * colon, comma, or comma and space ({@code 89 50 4e}, {@code 89:50:4e},
 * {@code 0x89, 0x50}). Either every pair carries a {@code 0x} or {@code 0X} prefix or
 * none does. The first gap fixes the separator for its line. A dump may continue on the
 * next line after a CRLF or LF, optionally preceded by the separator and followed by
 * spaces or tabs. The run must stand alone: no ASCII letter, digit or {@code _} may
 * touch its first or last pair. A continuation line whose last pair touches one is prose
 * that starts with hex letters, such as {@code faded}, and the dump ends with the line
 * before it.</p>
 */
final class HexDumpScanner {

  /** The bytes a scan keeps for format detection. */
  static final int HEADER_BYTES = 64;

  private final CharSequence text;
  private final int start;
  private final byte[] header = new byte[HEADER_BYTES];
  private int bytes;
  private int end;
  private int scannedEnd;

  /**
   * Scans the dump starting at an index.
   *
   * @param text The text.
   * @param start The index of the first pair, or of its {@code 0x} prefix.
   */
  HexDumpScanner(CharSequence text, int start) {
    this.text = text;
    this.start = start;
    this.end = start;
    this.scannedEnd = start;
    scan();
  }

  /**
   * Returns the index the scan started at.
   *
   * @return The start of the dump, when there is one.
   */
  int start() {
    return start;
  }

  /**
   * Returns the end of the last pair the scan read, whether or not it found a dump. A dump
   * that starts at a later pair of the same run is a part of this run, not a dump of its
   * own.
   *
   * @return The end of the run read, equal to the start when no pair starts there.
   */
  int scannedEnd() {
    return scannedEnd;
  }

  /**
   * Returns the exclusive end of the dump.
   *
   * @return The end, equal to the start when no dump begins there.
   */
  int end() {
    return end;
  }

  /**
   * Returns the number of bytes in the dump.
   *
   * @return The byte count.
   */
  int bytes() {
    return bytes;
  }

  /**
   * Returns the first decoded bytes.
   *
   * @return A copy of up to {@link #HEADER_BYTES} leading bytes.
   */
  byte[] header() {
    return Arrays.copyOf(header, Math.min(bytes, HEADER_BYTES));
  }

  /** Reads the run of pairs at the start index. */
  private void scan() {
    if (start > 0 && touches(text.charAt(start - 1))) {
      return;
    }
    final boolean prefixed = prefixAt(start);
    int p = pairEnd(start, prefixed);
    if (p < 0) {
      return;
    }
    add(p);
    int last = p;
    int lineEnd = -1;
    int lineBytes = 0;
    String separator = null;
    while (true) {
      final int lineNext = nextLine(p, separator, prefixed);
      if (lineNext >= 0) {
        lineEnd = last;
        lineBytes = bytes;
        separator = null;
        p = lineNext;
        add(p);
        last = p;
        continue;
      }
      final String gap = separator != null ? separator : gapAt(p);
      if (gap == null) {
        break;
      }
      final int next = matches(p, gap) ? pairEnd(p + gap.length(), prefixed) : -1;
      if (next < 0) {
        break;
      }
      separator = gap;
      p = next;
      add(p);
      last = p;
    }
    scannedEnd = last;
    if (last < text.length() && touches(text.charAt(last))) {
      if (lineEnd < 0) {
        bytes = 0;
        return;
      }
      // The last line runs into a word, so it is prose: the dump ends with the line before.
      last = lineEnd;
      bytes = lineBytes;
    }
    end = last;
  }

  /** Records the pair that ends at an index. */
  private void add(int pairEnd) {
    if (bytes < HEADER_BYTES) {
      header[bytes] = (byte) (hexValue(text.charAt(pairEnd - 2)) << 4
          | hexValue(text.charAt(pairEnd - 1)));
    }
    bytes++;
  }

  /**
   * Finds the end of the pair at an index.
   *
   * @return The index behind the pair, or {@code -1} if no pair starts there.
   */
  private int pairEnd(int at, boolean prefixed) {
    int p = at;
    if (prefixed) {
      if (!prefixAt(p)) {
        return -1;
      }
      p += 2;
    } else if (prefixAt(p)) {
      return -1;
    }
    if (p + 2 > text.length()) {
      return -1;
    }
    return hexValue(text.charAt(p)) >= 0 && hexValue(text.charAt(p + 1)) >= 0 ? p + 2 : -1;
  }

  /** Finds the separator between two pairs on one line, or {@code null}. */
  private String gapAt(int at) {
    if (matches(at, ", ")) {
      return ", ";
    }
    if (at < text.length()) {
      final char c = text.charAt(at);
      if (c == ' ' || c == ':' || c == ',') {
        return String.valueOf(c);
      }
      if (hexValue(c) >= 0 || c == '0') {
        return "";
      }
    }
    return null;
  }

  /**
   * Finds the first pair of the next line: the line's separator, or a single comma or
   * space, then CRLF or LF, then spaces or tabs.
   *
   * @return The end of that pair, or {@code -1} if the dump does not continue there.
   */
  private int nextLine(int at, String separator, boolean prefixed) {
    int p = at;
    if (separator != null && !separator.isEmpty() && matches(p, separator)) {
      p += separator.length();
    } else if (p < text.length() && (text.charAt(p) == ',' || text.charAt(p) == ' ')) {
      p++;
    }
    if (p < text.length() && text.charAt(p) == '\r') {
      p++;
    }
    if (p >= text.length() || text.charAt(p) != '\n') {
      return -1;
    }
    p++;
    while (p < text.length() && (text.charAt(p) == ' ' || text.charAt(p) == '\t')) {
      p++;
    }
    return pairEnd(p, prefixed);
  }

  private boolean prefixAt(int at) {
    return at + 1 < text.length() && text.charAt(at) == '0'
        && (text.charAt(at + 1) == 'x' || text.charAt(at + 1) == 'X');
  }

  private boolean matches(int at, String expected) {
    if (at + expected.length() > text.length()) {
      return false;
    }
    for (int i = 0; i < expected.length(); i++) {
      if (text.charAt(at + i) != expected.charAt(i)) {
        return false;
      }
    }
    return true;
  }

  /** An ASCII letter, digit or {@code _}, which may not touch a dump. */
  private boolean touches(char c) {
    return StringUtil.isAsciiLetter(c) || StringUtil.isAsciiDigit(c) || c == '_';
  }

  /**
   * Returns the value of a hexadecimal digit.
   *
   * @param c The character.
   * @return The digit value, or {@code -1} if {@code c} is not an ASCII hex digit.
   */
  static int hexValue(char c) {
    if (StringUtil.isAsciiDigit(c)) {
      return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
      return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
      return c - 'A' + 10;
    }
    return -1;
  }
}
