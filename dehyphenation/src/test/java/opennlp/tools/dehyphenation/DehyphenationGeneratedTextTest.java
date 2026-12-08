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

package opennlp.tools.dehyphenation;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Normalizes generated texts built from hyphens, line breaks, whitespace, letters of several
 * scripts, marks, digits and surrogates, and checks what every output must satisfy: the
 * output is the input with some runs deleted, the alignment maps each output character to
 * the equal input character, and each deleted run is an optional hyphen, indentation, one
 * line break and indentation between word characters.
 */
class DehyphenationGeneratedTextTest {

  private static final int ROUNDS = 4000;

  /** Word pieces, drawn for every other piece. */
  private static final String[] LETTERS = {
      "a", "b", "z", "Z", "word", "Ab", "e\u0301", "\u0416", "\u01C5", "\uD801\uDC00",
      "\u6771", "\u0939\u0940"
  };

  /** Lowercase word pieces, drawn for every other piece. */
  private static final String[] PLAIN_LETTERS = {"a", "b", "word", "ab"};

  /** Text pieces the generator draws from; repeated entries are drawn more often. */
  private static final String[] POOL = {
      "a", "b", "z", "Z", "word", "e\u0301", "\u0416", "\u01C5", "\uD801\uDC00", "\u6771",
      "\u0939\u0940", "7", "'", ".", " ", "\t", "\u00A0", "\u3000",
      "-", "-", "-", "\u00AD", "\u2010", "\u2011", "\u2013", "\uD803\uDEAD",
      "\n", "\n", "\r", "\r\n", "\u000B", "\f", "\u0085", "\u2028", "\u2029",
      "\uD83D\uDE00", "\uD800", "\u0301",
      "-\n", "-\n", "-\r\n ", "\u00AD\n", "\u2010\n", "- \u2029\t", "\uD803\uDEAD\n"
  };

  /** Lowercase pieces with no case, script or mark rule, for the reference implementation. */
  private static final String[] PLAIN_POOL = {
      "a", "b", "word", "7", " ", "\t", "\u00A0", "-", "-", "\u00AD", "\u2010", "\u2011",
      "\n", "\r", "\r\n", "\f", "\u2028",
      "-\n", "-\n", "-\r\n ", "\u00AD\n", "\u2010\n", "- \f\t", "a", "word"
  };

  private static final Set<Integer> HYPHENS =
      Set.of(0x002D, 0x00AD, 0x058A, 0x1400, 0x2010, 0x2E17, 0x10EAD);

  /** The default rules keep the deletion and alignment invariants and are idempotent. */
  @Test
  void testDefaultRulesOnGeneratedText() {
    final DehyphenationCharSequenceNormalizer normalizer =
        DehyphenationCharSequenceNormalizer.getInstance();
    final SplittableRandom random = new SplittableRandom(17);
    int joined = 0;
    for (int round = 0; round < ROUNDS; round++) {
      final String text = generate(random, LETTERS, POOL);
      final String out = checkInvariants(normalizer, text, false);
      assertEquals(out, normalizer.normalize(out).toString(), () -> describe(text));
      joined += out.equals(text) ? 0 : 1;
    }
    assertTrue(joined > ROUNDS / 8, "joined texts: " + joined);
  }

  /**
   * The lexicon rules keep the deletion and alignment invariants, and the lexicon is asked
   * only about texts that change, with words that hold no whitespace or soft hyphen.
   */
  @Test
  void testLexiconRulesOnGeneratedText() {
    final Set<String> words = Set.of("a", "b", "ab", "a-b", "word", "aword", "z", "zz");
    final List<String> asked = new ArrayList<>();
    final DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(word -> {
          asked.add(word.toString());
          return words.contains(word.toString());
        });
    final SplittableRandom random = new SplittableRandom(23);
    int joined = 0;
    for (int round = 0; round < ROUNDS; round++) {
      final String text = generate(random, LETTERS, POOL);
      asked.clear();
      final String out = checkInvariants(normalizer, text, true);
      if (out.equals(text)) {
        assertEquals(List.of(), asked, () -> describe(text));
      } else {
        joined++;
      }
      for (final String word : asked) {
        assertTrue(!word.isEmpty() && word.codePoints().allMatch(c -> Character.isLetterOrDigit(c)
            || c == '-' || Character.getType(c) == Character.NON_SPACING_MARK
            || Character.getType(c) == Character.COMBINING_SPACING_MARK),
            () -> describe(word) + " from " + describe(text));
      }
    }
    assertTrue(joined > ROUNDS / 8, "joined texts: " + joined);
  }

  /** On lowercase text the default rules match a reference that scans characters. */
  @Test
  void testDefaultRulesMatchTheReferenceOnPlainText() {
    final DehyphenationCharSequenceNormalizer normalizer =
        DehyphenationCharSequenceNormalizer.getInstance();
    final SplittableRandom random = new SplittableRandom(29);
    int joined = 0;
    for (int round = 0; round < ROUNDS; round++) {
      final String text = generate(random, PLAIN_LETTERS, PLAIN_POOL);
      final String expected = reference(text);
      assertEquals(expected, normalizer.normalize(text).toString(), () -> describe(text));
      joined += expected.equals(text) ? 0 : 1;
    }
    assertTrue(joined > ROUNDS / 8, "joined texts: " + joined);
  }

  /**
   * Checks the output of one text against the deletion and alignment invariants.
   *
   * @param normalizer The normalizer.
   * @param text The input text.
   * @param lexicon Whether a deleted run may follow a kept hyphen.
   * @return The normalized text.
   */
  private String checkInvariants(DehyphenationCharSequenceNormalizer normalizer, String text,
      boolean lexicon) {
    final String out = normalizer.normalize(text).toString();
    final AlignedText aligned = normalizer.normalizeAligned(text);
    assertEquals(out, aligned.normalizedString(), () -> describe(text));
    int previous = 0;
    for (int k = 0; k < out.length(); k++) {
      final Span span = aligned.toOriginalSpan(k, k + 1);
      final int at = span.getStart();
      assertEquals(1, span.length(), () -> describe(text));
      assertEquals(text.charAt(at), out.charAt(k), () -> describe(text));
      final int gapStart = previous;
      assertTrue(at == gapStart || isJoin(text, gapStart, at, lexicon),
          () -> "deleted [" + gapStart + ", " + at + ") of " + describe(text));
      previous = at + 1;
    }
    assertEquals(text.length(), previous, () -> describe(text));
    return out;
  }

  /**
   * Tests whether a deleted run is a join: an optional hyphen after a letter, or a kept
   * hyphen before the run, then indentation, one line break and indentation before a letter.
   *
   * @param text The input text.
   * @param start The start of the deleted run.
   * @param end The end of the deleted run.
   * @param lexicon Whether the hyphen before the run may be kept.
   * @return {@code true} if the run is a join.
   */
  private boolean isJoin(String text, int start, int end, boolean lexicon) {
    if (start == 0 || end >= text.length() || !Character.isLetter(text.codePointAt(end))) {
      return false;
    }
    int i = start;
    final int first = text.codePointAt(i);
    int hyphen = -1;
    if (HYPHENS.contains(first)) {
      hyphen = i;
      i += Character.charCount(first);
    } else if (lexicon && HYPHENS.contains(text.codePointBefore(start))) {
      hyphen = start - Character.charCount(text.codePointBefore(start));
    }
    if (hyphen < 0 || !endsWithLetter(text, hyphen)) {
      return false;
    }
    while (i < end && isIndentation(text.charAt(i))) {
      i++;
    }
    if (i == end || !isLineBreak(text.charAt(i))) {
      return false;
    }
    i += text.startsWith("\r\n", i) ? 2 : 1;
    while (i < end && isIndentation(text.charAt(i))) {
      i++;
    }
    return i == end;
  }

  /**
   * The default rule on text without uppercase letters, marks or scripts that break lines
   * without hyphens, written as a scan over characters.
   *
   * @param text The input text.
   * @return The joined text.
   */
  private String reference(String text) {
    final StringBuilder out = new StringBuilder();
    int i = 0;
    while (i < text.length()) {
      final char c = text.charAt(i);
      if ((c == '-' || c == '\u00AD' || c == '\u2010') && i > 0
          && Character.isLetter(text.charAt(i - 1))) {
        int j = i + 1;
        while (j < text.length() && isIndentation(text.charAt(j))) {
          j++;
        }
        if (j < text.length() && isLineBreak(text.charAt(j))) {
          j += text.startsWith("\r\n", j) ? 2 : 1;
          while (j < text.length() && isIndentation(text.charAt(j))) {
            j++;
          }
          if (j < text.length() && Character.isLetter(text.charAt(j))) {
            i = j;
            continue;
          }
        }
      }
      out.append(c);
      i++;
    }
    return out.toString();
  }

  private boolean endsWithLetter(String text, int end) {
    int i = end;
    while (i > 0 && isMark(text.codePointBefore(i))) {
      i -= Character.charCount(text.codePointBefore(i));
    }
    return i > 0 && Character.isLetter(text.codePointBefore(i));
  }

  private boolean isMark(int codePoint) {
    final int type = Character.getType(codePoint);
    return type == Character.NON_SPACING_MARK || type == Character.COMBINING_SPACING_MARK
        || type == Character.ENCLOSING_MARK;
  }

  private boolean isLineBreak(char c) {
    return c == '\n' || c == '\u000B' || c == '\f' || c == '\r' || c == '\u0085'
        || c == '\u2028' || c == '\u2029';
  }

  private boolean isIndentation(char c) {
    return c == ' ' || c == '\t' || c == '\u00A0' || c == '\u3000';
  }

  /**
   * Builds a text of up to 16 pieces that alternate between word pieces and any pieces.
   *
   * @param random The random source.
   * @param letters The word pieces.
   * @param pool The pieces of any kind.
   * @return The text.
   */
  private String generate(SplittableRandom random, String[] letters, String[] pool) {
    final StringBuilder text = new StringBuilder();
    final int pieces = random.nextInt(17);
    final int first = random.nextInt(2);
    for (int p = 0; p < pieces; p++) {
      final String[] from = (p + first) % 2 == 0 ? letters : pool;
      text.append(from[random.nextInt(from.length)]);
    }
    return text.toString();
  }

  /**
   * Writes a text with its non-ASCII and control characters escaped, for failure messages.
   *
   * @param text The text.
   * @return The escaped text in quotes.
   */
  private String describe(String text) {
    final StringBuilder out = new StringBuilder("\"");
    for (int i = 0; i < text.length(); i++) {
      final char c = text.charAt(i);
      if (c < 0x20 || c > 0x7E) {
        out.append("\\u").append(Integer.toHexString(0x10000 | c).substring(1));
      } else {
        out.append(c);
      }
    }
    return out.append('"').toString();
  }
}
