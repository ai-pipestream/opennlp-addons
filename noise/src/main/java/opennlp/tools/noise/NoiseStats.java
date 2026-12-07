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

import java.util.HashSet;
import java.util.Set;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Document-level quality counts in the manner of the Gopher quality filters
 * (Rae et al. 2021) and the C4 line filter (Raffel et al. 2020).
 *
 * <p>These are measurements only. No threshold is applied: the caller decides what a
 * value means. The ratio methods return {@code 0} when their denominator is {@code 0}.
 * All lengths are in code points.</p>
 *
 * <p>A word is a token delimited by Unicode {@code White_Space} that keeps at least one
 * code point once surrounding punctuation is trimmed, the same core that
 * {@link StructuralNoiseScorer} examines. A line ends at a mandatory break of UAX #14:
 * line feed, vertical tab, form feed, carriage return, next line, line separator or
 * paragraph separator. Lines are trimmed of {@code White_Space}, and blank lines are not
 * counted.</p>
 *
 * @param chars The code points in the text.
 * @param words The words.
 * @param wordChars The code points in the word cores.
 * @param lines The non-blank lines.
 * @param symbols The {@code #} characters plus ellipses: U+2026 HORIZONTAL ELLIPSIS, or a
 *                run of three or more full stops counted once.
 * @param terminalLines The lines whose last code point is terminal punctuation, see
 *                      {@link #terminalPunctuationFraction()}.
 * @param duplicateLines The lines that repeat an earlier trimmed line exactly.
 * @param duplicateLineChars The code points of the trimmed repeating lines.
 * @since 3.0.0
 */
public record NoiseStats(int chars, int words, int wordChars, int lines, int symbols,
                         int terminalLines, int duplicateLines, int duplicateLineChars) {

  /** Full stops in a run that count as one ellipsis. */
  private static final int ELLIPSIS_STOPS = 3;

  /**
   * Validates the counts.
   *
   * @throws IllegalArgumentException Thrown if a count is negative, a word count
   *         exceeds the characters it is made of, or a line count exceeds
   *         {@code lines}.
   */
  public NoiseStats {
    ParamChecks.requireNonNegative(chars, "chars");
    ParamChecks.requireNonNegative(words, "words");
    ParamChecks.requireNonNegative(wordChars, "wordChars");
    ParamChecks.requireNonNegative(lines, "lines");
    ParamChecks.requireNonNegative(symbols, "symbols");
    ParamChecks.requireNonNegative(terminalLines, "terminalLines");
    ParamChecks.requireNonNegative(duplicateLines, "duplicateLines");
    ParamChecks.requireNonNegative(duplicateLineChars, "duplicateLineChars");
    if (words > wordChars || wordChars > chars) {
      throw new IllegalArgumentException("words must not exceed wordChars or chars");
    }
    if (terminalLines > lines || duplicateLines > lines) {
      throw new IllegalArgumentException("terminalLines and duplicateLines must not exceed lines");
    }
    if (duplicateLines > duplicateLineChars || duplicateLineChars > chars) {
      throw new IllegalArgumentException(
          "duplicateLines must not exceed duplicateLineChars or chars");
    }
  }

  /**
   * Measures a text.
   *
   * @param text The text. Must not be {@code null}.
   * @return The counts.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  public static NoiseStats of(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final Counter counter = new Counter(text);
    counter.countWords();
    counter.countSymbols();
    counter.countLines();
    return new NoiseStats(Character.codePointCount(text, 0, text.length()), counter.words,
        counter.wordChars, counter.lines, counter.symbols, counter.terminalLines,
        counter.duplicateLines, counter.duplicateLineChars);
  }

  /**
   * The symbols per word. Gopher drops documents above {@code 0.1}.
   *
   * @return {@code symbols / words}.
   */
  public double symbolToWordRatio() {
    return ratio(symbols, words);
  }

  /**
   * The mean word core length in code points. Gopher keeps documents between
   * {@code 3} and {@code 10}.
   *
   * @return {@code wordChars / words}.
   */
  public double meanWordLength() {
    return ratio(wordChars, words);
  }

  /**
   * The share of lines that end in terminal punctuation: C4's {@code .}, {@code !},
   * {@code ?} and {@code "}, the apostrophe, and their common non-ASCII forms, namely
   * the right single and double quotation marks, the right guillemet, the horizontal
   * ellipsis, the ideographic full stop, the fullwidth exclamation mark, question mark
   * and full stop, the Arabic question mark and full stop, and the Devanagari danda.
   * C4 keeps only such lines.
   *
   * @return {@code terminalLines / lines}.
   */
  public double terminalPunctuationFraction() {
    return ratio(terminalLines, lines);
  }

  /**
   * The share of lines that repeat an earlier line.
   *
   * @return {@code duplicateLines / lines}.
   */
  public double duplicateLineFraction() {
    return ratio(duplicateLines, lines);
  }

  /**
   * The share of code points in repeating lines. Gopher drops documents above
   * {@code 0.2}.
   *
   * @return {@code duplicateLineChars / chars}.
   */
  public double duplicateLineCharFraction() {
    return ratio(duplicateLineChars, chars);
  }

  private static double ratio(int numerator, int denominator) {
    return denominator == 0 ? 0.0 : (double) numerator / denominator;
  }

  /** Accumulates the counts of one text. */
  private static final class Counter {

    private final CharSequence text;
    private int words;
    private int wordChars;
    private int lines;
    private int symbols;
    private int terminalLines;
    private int duplicateLines;
    private int duplicateLineChars;

    private Counter(CharSequence text) {
      this.text = text;
    }

    /** Counts whitespace-delimited tokens with a non-empty core. */
    private void countWords() {
      final int length = text.length();
      int i = 0;
      while (i < length) {
        if (StringUtil.isUnicodeWhitespace(text.charAt(i))) {
          i++;
          continue;
        }
        final int start = i;
        while (i < length && !StringUtil.isUnicodeWhitespace(text.charAt(i))) {
          i++;
        }
        final int coreStart = WordCore.start(text, start, i);
        final int coreEnd = WordCore.end(text, coreStart, i);
        if (coreStart < coreEnd) {
          words++;
          wordChars += Character.codePointCount(text, coreStart, coreEnd);
        }
      }
    }

    /** Counts number signs, horizontal ellipses and runs of three or more full stops. */
    private void countSymbols() {
      int stops = 0;
      for (int i = 0; i < text.length(); i++) {
        final char c = text.charAt(i);
        if (c == '.') {
          stops++;
          continue;
        }
        if (stops >= ELLIPSIS_STOPS) {
          symbols++;
        }
        stops = 0;
        if (c == '#' || c == '\u2026') {
          symbols++;
        }
      }
      if (stops >= ELLIPSIS_STOPS) {
        symbols++;
      }
    }

    /** Counts non-blank lines, their terminal punctuation and their exact repeats. */
    private void countLines() {
      final Set<String> seen = new HashSet<>();
      final int length = text.length();
      int start = 0;
      while (start <= length) {
        int end = start;
        while (end < length && !isLineBreak(text.charAt(end))) {
          end++;
        }
        countLine(seen, start, end);
        start = end + 1;
      }
    }

    /**
     * Counts one line once {@code White_Space} is trimmed from both ends.
     *
     * @param seen The trimmed lines counted so far.
     * @param from The line start.
     * @param to The exclusive line end.
     */
    private void countLine(Set<String> seen, int from, int to) {
      int start = from;
      int end = to;
      while (start < end && StringUtil.isUnicodeWhitespace(text.charAt(start))) {
        start++;
      }
      while (end > start && StringUtil.isUnicodeWhitespace(text.charAt(end - 1))) {
        end--;
      }
      if (start == end) {
        return;
      }
      lines++;
      if (isTerminal(Character.codePointBefore(text, end))) {
        terminalLines++;
      }
      if (!seen.add(text.subSequence(start, end).toString())) {
        duplicateLines++;
        duplicateLineChars += Character.codePointCount(text, start, end);
      }
    }

    /**
     * Whether a character is a mandatory line break of UAX #14: classes BK, CR, LF and NL.
     *
     * @param c The character.
     * @return {@code true} for a line break.
     */
    private boolean isLineBreak(char c) {
      return c == '\n' || c == '\u000B' || c == '\f' || c == '\r' || c == '\u0085'
          || c == '\u2028' || c == '\u2029';
    }

    /**
     * Whether a code point ends a sentence or a quoted sentence at the end of a line.
     *
     * @param codePoint The last code point of a trimmed line.
     * @return {@code true} for terminal punctuation.
     */
    private boolean isTerminal(int codePoint) {
      return switch (codePoint) {
        case '.', '!', '?', '"', '\'', '\u2019', '\u201D', '\u00BB', '\u2026', '\u3002',
             '\uFF01', '\uFF1F', '\uFF0E', '\u061F', '\u06D4', '\u0964' -> true;
        default -> false;
      };
    }
  }
}
