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
 * <p>The run check of {@link MojibakeRuns} needs every character of a run of non-ASCII
 * characters to decode. It misses text that was damaged further: a character outside the
 * image next to it, a byte Windows-1252 leaves undefined replaced by U+FFFD, and UTF-8 read
 * as MacRoman. This scan looks at each sequence on its own, so it finds those too.</p>
 *
 * <p>A two-character image can occur by chance in clean text, such as an accented
 * capital before a typographic quote, so a sequence counts only when it decodes to a
 * character mojibake is usually made of. For Windows-1252, a two-byte sequence must
 * decode to U+00A0 to U+017F (Latin-1 Supplement and Latin Extended-A) or U+0370 to
 * U+04FF (Greek and Cyrillic), and a longer one to any scalar value. MacRoman maps its
 * upper bytes to the accented lowercase letters that follow quotes and dashes in clean
 * text, so for MacRoman a two-byte sequence must decode to U+00A0 to U+00FF and a
 * three-byte one must start with byte 0xE2 and decode to U+2000 to U+214F, the general
 * punctuation, currency and letterlike symbols. These are the ranges the character
 * classes of <a href="https://github.com/rspeer/python-ftfy">ftfy</a> single out. A
 * sequence with no sequence image next to it must also pass
 * {@link Utf8Images#acceptsSingle(CharSequence, int, int, int)}.</p>
 *
 * <p>A U+FFFD in a continuation slot stands for one of the five bytes Windows-1252
 * leaves undefined, 0x81, 0x8D, 0x8F, 0x90 and 0x9D; the sequence counts when one of
 * them completes it to a character that passes these rules.</p>
 */
final class MojibakeSequences {

  private static final int REPLACEMENT = 0xFFFD;

  /** The continuation slot value of a byte a decoder replaced with U+FFFD. */
  private static final int LOST = 0;

  /** The bytes Windows-1252 leaves undefined, which a decoder may replace with U+FFFD. */
  private static final int[] UNDEFINED = {0x81, 0x8D, 0x8F, 0x90, 0x9D};

  private enum CodePage {
    WINDOWS_1252, MAC_ROMAN;

    int byteOf(char c) {
      return this == WINDOWS_1252 ? CodePages.windows1252(c) : CodePages.macRoman(c);
    }
  }

  /** The code pages in the order they are tried. */
  private static final CodePage[] PAGES = CodePage.values();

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
    boolean several = false;
    int i = 0;
    while (i < text.length()) {
      final int length = sequenceLength(text, i, false);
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
        several = true;
        continue;
      }
      addRun(text, runStart, runEnd, several, type, found);
      runStart = start;
      runEnd = end;
      several = false;
    }
    addRun(text, runStart, runEnd, several, type, found);
    return found;
  }

  /**
   * Reports a run of sequence images; a run of one image only when that image passes
   * {@link Utf8Images#acceptsSingle(CharSequence, int, int, int)}.
   *
   * @param text The text.
   * @param start The run start, or -1 when there is no run.
   * @param end The run end.
   * @param several Whether the run has more than one sequence.
   * @param type The artifact type to report.
   * @param found The list to add the finding to.
   */
  private static void addRun(CharSequence text, int start, int end, boolean several,
      String type, List<TextArtifact> found) {
    if (start >= 0 && (several || sequenceLength(text, start, true) == end - start)) {
      found.add(new TextArtifact(new Span(start, end), type));
    }
  }

  /**
   * Measures the sequence image starting at an index, in the first code page that has one.
   *
   * @param text The text.
   * @param at The candidate lead.
   * @param single Whether the sequence must also pass the test for a single image.
   * @return The image length in characters, or {@code 0} when none starts here.
   */
  private static int sequenceLength(CharSequence text, int at, boolean single) {
    if (text.charAt(at) < 0x80) {
      return 0;
    }
    for (final CodePage page : PAGES) {
      final int length = imageLength(page, text, at, single);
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
   * @param single Whether the sequence must also pass the test for a single image.
   * @return The image length, or {@code 0} when the characters are no valid image.
   */
  private static int imageLength(CodePage page, CharSequence text, int at, boolean single) {
    final int lead = page.byteOf(text.charAt(at));
    final int continuations = Utf8Images.continuations(lead);
    if (continuations == 0 || at + continuations >= text.length()) {
      return 0;
    }
    int slots = 0;
    for (int k = 0; k < continuations; k++) {
      final char next = text.charAt(at + 1 + k);
      final int b = page.byteOf(next);
      if (Utf8Images.isContinuation(b)) {
        slots |= b << (8 * k);
      } else if (next != REPLACEMENT || page != CodePage.WINDOWS_1252) {
        // Only Windows-1252 leaves bytes in the continuation range undefined.
        return 0;
      }
    }
    final Sequence sequence = new Sequence(page, text, at, lead, continuations, single);
    return sequence.accepts(slots, 0, Utf8Images.leadBits(lead, continuations))
        ? 1 + continuations : 0;
  }

  /**
   * One candidate sequence image and the rules it must pass.
   *
   * @param page The code page of the image.
   * @param text The text.
   * @param at The index of the lead image.
   * @param lead The lead byte.
   * @param continuations The continuation count of the lead.
   * @param single Whether the sequence must also pass the test for a single image.
   */
  private record Sequence(CodePage page, CharSequence text, int at, int lead,
      int continuations, boolean single) {

    /**
     * Decodes the continuation slots from an index on, trying each undefined byte in a
     * lost slot, and tests whether a completion passes the rules.
     *
     * @param slots The continuation bytes, one per byte of the value from the lowest,
     *              {@link #LOST} for a byte replaced with U+FFFD.
     * @param index The first slot left to decode.
     * @param partial The value decoded from the lead and the earlier slots.
     * @return {@code true} if a completion passes.
     */
    boolean accepts(int slots, int index, int partial) {
      if (index == continuations) {
        return Utf8Images.isScalar(continuations, partial) && isTarget(partial)
            && (!single || Utf8Images.acceptsSingle(text, at, continuations, partial));
      }
      final int slot = (slots >>> (8 * index)) & 0xFF;
      if (slot != LOST) {
        return (index > 0 || Utf8Images.secondByteAllowed(lead, slot))
            && accepts(slots, index + 1, Utf8Images.append(partial, slot));
      }
      for (final int b : UNDEFINED) {
        if ((index > 0 || Utf8Images.secondByteAllowed(lead, b))
            && accepts(slots, index + 1, Utf8Images.append(partial, b))) {
          return true;
        }
      }
      return false;
    }

    /**
     * Tests whether a complete sequence decodes to a character mojibake is made of.
     *
     * @param scalar The decoded scalar value.
     * @return {@code true} for a target character.
     */
    private boolean isTarget(int scalar) {
      if (page == CodePage.WINDOWS_1252) {
        return continuations > 1 || (scalar >= 0xA0 && scalar <= 0x17F)
            || (scalar >= 0x370 && scalar <= 0x4FF);
      }
      if (continuations == 1) {
        return scalar >= 0xA0 && scalar <= 0xFF;
      }
      return continuations == 2 && lead == 0xE2 && scalar >= 0x2000 && scalar <= 0x214F;
    }
  }
}
