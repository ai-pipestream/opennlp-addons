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

import java.util.Arrays;

/**
 * Reverse tables of the single-byte code pages whose decoding of UTF-8 bytes makes
 * mojibake: for a character, the byte that encodes it.
 *
 * <ul>
 *   <li>Windows-1252 places the characters of
 *   <a href="https://www.unicode.org/Public/MAPPINGS/VENDORS/MICSFT/WINDOWS/CP1252.TXT">
 *   CP1252.TXT</a> at 0x80 to 0x9F. Characters up to U+00FF map to their identity byte,
 *   which covers ISO-8859-1 and keeps the C1 controls for text damaged through it.</li>
 *   <li>MacRoman follows the
 *   <a href="https://encoding.spec.whatwg.org/index-macintosh.txt">macintosh index</a> of
 *   the WHATWG Encoding Standard, which has 0xDB as U+20AC EURO SIGN as in Mac OS 8.5 and
 *   later.</li>
 * </ul>
 */
final class CodePages {

  /** The characters MacRoman assigns to 0x80 to 0xFF, indexed by byte minus 0x80. */
  private static final char[] MAC_ROMAN_HIGH = {
      '\u00C4', '\u00C5', '\u00C7', '\u00C9', '\u00D1', '\u00D6', '\u00DC', '\u00E1', // 0x80
      '\u00E0', '\u00E2', '\u00E4', '\u00E3', '\u00E5', '\u00E7', '\u00E9', '\u00E8', // 0x88
      '\u00EA', '\u00EB', '\u00ED', '\u00EC', '\u00EE', '\u00EF', '\u00F1', '\u00F3', // 0x90
      '\u00F2', '\u00F4', '\u00F6', '\u00F5', '\u00FA', '\u00F9', '\u00FB', '\u00FC', // 0x98
      '\u2020', '\u00B0', '\u00A2', '\u00A3', '\u00A7', '\u2022', '\u00B6', '\u00DF', // 0xA0
      '\u00AE', '\u00A9', '\u2122', '\u00B4', '\u00A8', '\u2260', '\u00C6', '\u00D8', // 0xA8
      '\u221E', '\u00B1', '\u2264', '\u2265', '\u00A5', '\u00B5', '\u2202', '\u2211', // 0xB0
      '\u220F', '\u03C0', '\u222B', '\u00AA', '\u00BA', '\u03A9', '\u00E6', '\u00F8', // 0xB8
      '\u00BF', '\u00A1', '\u00AC', '\u221A', '\u0192', '\u2248', '\u2206', '\u00AB', // 0xC0
      '\u00BB', '\u2026', '\u00A0', '\u00C0', '\u00C3', '\u00D5', '\u0152', '\u0153', // 0xC8
      '\u2013', '\u2014', '\u201C', '\u201D', '\u2018', '\u2019', '\u00F7', '\u25CA', // 0xD0
      '\u00FF', '\u0178', '\u2044', '\u20AC', '\u2039', '\u203A', '\uFB01', '\uFB02', // 0xD8
      '\u2021', '\u00B7', '\u201A', '\u201E', '\u2030', '\u00C2', '\u00CA', '\u00C1', // 0xE0
      '\u00CB', '\u00C8', '\u00CD', '\u00CE', '\u00CF', '\u00CC', '\u00D3', '\u00D4', // 0xE8
      '\uF8FF', '\u00D2', '\u00DA', '\u00DB', '\u00D9', '\u0131', '\u02C6', '\u02DC', // 0xF0
      '\u00AF', '\u02D8', '\u02D9', '\u02DA', '\u00B8', '\u02DD', '\u02DB', '\u02C7' // 0xF8
  };

  /** {@link #MAC_ROMAN_HIGH} sorted, for binary search. */
  private static final char[] MAC_ROMAN_SORTED;

  /** The byte of each entry of {@link #MAC_ROMAN_SORTED}. */
  private static final int[] MAC_ROMAN_BYTES;

  static {
    MAC_ROMAN_SORTED = MAC_ROMAN_HIGH.clone();
    Arrays.sort(MAC_ROMAN_SORTED);
    MAC_ROMAN_BYTES = new int[MAC_ROMAN_SORTED.length];
    for (int i = 0; i < MAC_ROMAN_HIGH.length; i++) {
      MAC_ROMAN_BYTES[Arrays.binarySearch(MAC_ROMAN_SORTED, MAC_ROMAN_HIGH[i])] = 0x80 + i;
    }
  }

  private CodePages() {
  }

  /**
   * Maps a character to its Windows-1252 byte, with the ISO-8859-1 fallback.
   *
   * @param c The character.
   * @return The byte value 0x00 to 0xFF, or -1 when the code page has no byte for it.
   */
  static int windows1252(char c) {
    if (c <= 0xFF) {
      return c;
    }
    return switch (c) {
      case '\u20AC' -> 0x80;
      case '\u201A' -> 0x82;
      case '\u0192' -> 0x83;
      case '\u201E' -> 0x84;
      case '\u2026' -> 0x85;
      case '\u2020' -> 0x86;
      case '\u2021' -> 0x87;
      case '\u02C6' -> 0x88;
      case '\u2030' -> 0x89;
      case '\u0160' -> 0x8A;
      case '\u2039' -> 0x8B;
      case '\u0152' -> 0x8C;
      case '\u017D' -> 0x8E;
      case '\u2018' -> 0x91;
      case '\u2019' -> 0x92;
      case '\u201C' -> 0x93;
      case '\u201D' -> 0x94;
      case '\u2022' -> 0x95;
      case '\u2013' -> 0x96;
      case '\u2014' -> 0x97;
      case '\u02DC' -> 0x98;
      case '\u2122' -> 0x99;
      case '\u0161' -> 0x9A;
      case '\u203A' -> 0x9B;
      case '\u0153' -> 0x9C;
      case '\u017E' -> 0x9E;
      case '\u0178' -> 0x9F;
      default -> -1;
    };
  }

  /**
   * Maps a character to its MacRoman byte.
   *
   * @param c The character.
   * @return The byte value 0x00 to 0xFF, or -1 when the code page has no byte for it.
   */
  static int macRoman(char c) {
    if (c < 0x80) {
      return c;
    }
    final int at = Arrays.binarySearch(MAC_ROMAN_SORTED, c);
    return at >= 0 ? MAC_ROMAN_BYTES[at] : -1;
  }
}
