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
import java.util.List;

import opennlp.tools.util.Span;

/**
 * Finds mojibake one UTF-8 sequence at a time: a character that is the image of a UTF-8
 * lead byte followed by the images of the continuation bytes that lead needs, in
 * Windows-1252 or MacRoman.
 *
 * <p>The round trip of {@link CursorArtifactDetector} needs a whole run of non-ASCII
 * characters to decode. It misses text that was damaged further: a genuine character next
 * to the image, a byte Windows-1252 leaves undefined replaced by U+FFFD, and UTF-8 read
 * as MacRoman. This scan looks at each sequence on its own, so it finds those too.</p>
 *
 * <p>A two-character image can occur by chance in genuine text, such as an accented
 * capital before a typographic quote, so a sequence counts only when it decodes to a
 * character mojibake is usually made of. For Windows-1252, a two-byte sequence must
 * decode to U+00A0 to U+017F (Latin-1 Supplement and Latin Extended-A) or U+0370 to
 * U+04FF (Greek and Cyrillic), and a longer one to any scalar value. For MacRoman, whose
 * upper half holds the accented lowercase letters that follow quotes and dashes in
 * genuine text, a two-byte sequence must decode to U+00A0 to U+00FF and a three-byte one
 * must start with byte 0xE2 and decode to U+2000 to U+214F, the general punctuation,
 * currency and letterlike symbols. These are the ranges the character classes of
 * <a href="https://github.com/rspeer/python-ftfy">ftfy</a> single out.</p>
 */
final class MojibakeSequences {

  private static final int REPLACEMENT = 0xFFFD;

  /** A continuation slot whose byte a decoder replaced with U+FFFD. */
  private static final int LOST = -1;

  private enum CodePage {
    WINDOWS_1252, MAC_ROMAN;

    int byteOf(char c) {
      return this == WINDOWS_1252 ? CodePages.windows1252(c) : CodePages.macRoman(c);
    }
  }

  private MojibakeSequences() {
  }

  /**
   * Finds each maximal stretch of adjacent sequence images, leaving out sequences that
   * overlap a finding in {@code skip}.
   *
   * @param text The text to scan.
   * @param skip Ordered, non-overlapping findings that take precedence.
   * @param type The artifact type to report.
   * @return The ordered findings, which do not overlap {@code skip}.
   */
  static List<TextArtifact> scan(CharSequence text, List<TextArtifact> skip, String type) {
    final List<TextArtifact> found = new ArrayList<>();
    int skipIndex = 0;
    int runStart = -1;
    int runEnd = -1;
    int i = 0;
    while (i < text.length()) {
      final int length = sequenceLength(text, i);
      if (length == 0) {
        i++;
        continue;
      }
      final int start = i;
      final int end = i + length;
      i = end;
      while (skipIndex < skip.size() && skip.get(skipIndex).span().getEnd() <= start) {
        skipIndex++;
      }
      if (skipIndex < skip.size() && skip.get(skipIndex).span().getStart() < end) {
        continue;
      }
      if (runEnd == start) {
        runEnd = end;
        continue;
      }
      if (runStart >= 0) {
        found.add(new TextArtifact(new Span(runStart, runEnd), type));
      }
      runStart = start;
      runEnd = end;
    }
    if (runStart >= 0) {
      found.add(new TextArtifact(new Span(runStart, runEnd), type));
    }
    return found;
  }

  /**
   * Measures the sequence image starting at an index, in the first code page that has one.
   *
   * @param text The text.
   * @param at The candidate lead.
   * @return The image length in characters, or {@code 0} when none starts here.
   */
  private static int sequenceLength(CharSequence text, int at) {
    if (text.charAt(at) < 0x80) {
      return 0;
    }
    for (final CodePage page : CodePage.values()) {
      final int length = imageLength(page, text, at);
      if (length > 0) {
        return length;
      }
    }
    return 0;
  }

  /**
   * Measures the sequence image starting at an index in one code page.
   *
   * @param page The code page.
   * @param text The text.
   * @param at The candidate lead.
   * @return The image length, or {@code 0} when the characters are no valid image.
   */
  private static int imageLength(CodePage page, CharSequence text, int at) {
    final int lead = page.byteOf(text.charAt(at));
    final int continuations = continuations(lead);
    if (continuations == 0 || at + continuations >= text.length()) {
      return 0;
    }
    final int[] slots = new int[continuations];
    for (int k = 0; k < continuations; k++) {
      final char next = text.charAt(at + 1 + k);
      final int b = page.byteOf(next);
      if (b >= 0x80 && b <= 0xBF) {
        slots[k] = b;
      } else if (next == REPLACEMENT && page == CodePage.WINDOWS_1252) {
        // Only Windows-1252 leaves bytes in the continuation range undefined.
        slots[k] = LOST;
      } else {
        return 0;
      }
    }
    if (slots[0] != LOST && !secondByteAllowed(lead, slots[0])) {
      return 0;
    }
    final int scalar = decode(lead, slots);
    final boolean accepted;
    if (scalar == LOST) {
      accepted = lostTarget(page, lead, continuations);
    } else {
      accepted = scalar >= minimum(continuations) && scalar <= maximum(continuations)
          && (scalar < 0xD800 || scalar > 0xDFFF) && target(page, lead, continuations, scalar);
    }
    return accepted ? 1 + continuations : 0;
  }

  /**
   * Counts the continuation bytes a UTF-8 lead byte needs.
   *
   * @param lead The byte, or -1.
   * @return 1 to 3, or 0 when the byte cannot lead a multibyte sequence.
   */
  private static int continuations(int lead) {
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

  private static int minimum(int continuations) {
    return continuations == 1 ? 0x80 : continuations == 2 ? 0x800 : 0x10000;
  }

  private static int maximum(int continuations) {
    return continuations == 1 ? 0x7FF : continuations == 2 ? 0xFFFF : 0x10FFFF;
  }

  /**
   * Applies the second-byte ranges of RFC 3629 that rule out overlong forms, surrogates
   * and values past U+10FFFF before the sequence is complete.
   *
   * @param lead The lead byte.
   * @param second The first continuation byte.
   * @return {@code true} if the pair may start a well-formed sequence.
   */
  private static boolean secondByteAllowed(int lead, int second) {
    return switch (lead) {
      case 0xE0 -> second >= 0xA0;
      case 0xED -> second <= 0x9F;
      case 0xF0 -> second >= 0x90;
      case 0xF4 -> second <= 0x8F;
      default -> true;
    };
  }

  /**
   * Decodes a complete sequence.
   *
   * @param lead The lead byte.
   * @param slots The continuation bytes.
   * @return The scalar value, or {@link #LOST} when a byte was replaced.
   */
  private static int decode(int lead, int[] slots) {
    int scalar = lead & (0x3F >> slots.length);
    for (final int slot : slots) {
      if (slot == LOST) {
        return LOST;
      }
      scalar = (scalar << 6) | (slot & 0x3F);
    }
    return scalar;
  }

  /**
   * Tests whether a complete sequence decodes to a character mojibake is made of.
   *
   * @param page The code page.
   * @param lead The lead byte.
   * @param continuations The continuation count.
   * @param scalar The decoded scalar value.
   * @return {@code true} for a target character.
   */
  private static boolean target(CodePage page, int lead, int continuations, int scalar) {
    if (page == CodePage.WINDOWS_1252) {
      return continuations > 1 || (scalar >= 0xA0 && scalar <= 0x17F)
          || (scalar >= 0x370 && scalar <= 0x4FF);
    }
    if (continuations == 1) {
      return scalar >= 0xA0 && scalar <= 0xFF;
    }
    return continuations == 2 && lead == 0xE2 && scalar >= 0x2000 && scalar <= 0x214F;
  }

  /**
   * Tests whether a sequence with a replaced byte could have decoded to a target. Only
   * Windows-1252 has replaced bytes, and longer sequences decode to any scalar there.
   *
   * @param page The code page.
   * @param lead The lead byte.
   * @param continuations The continuation count.
   * @return {@code true} if some completion is a target character.
   */
  private static boolean lostTarget(CodePage page, int lead, int continuations) {
    if (continuations > 1) {
      return page == CodePage.WINDOWS_1252;
    }
    final int low = (lead & 0x1F) << 6;
    for (int scalar = low; scalar <= low + 0x3F; scalar++) {
      if (target(page, lead, 1, scalar)) {
        return true;
      }
    }
    return false;
  }
}
