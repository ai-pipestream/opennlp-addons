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

package opennlp.tools.extraction;

import java.math.BigDecimal;
import java.text.Normalizer;

import opennlp.tools.commons.Internal;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.CharClass;
import opennlp.tools.util.normalizer.UnicodeWhitespace;

/**
 * Scans decimal digits with strict grouping, an optional fractional part, an optional
 * exponent, and optional scale markers for the typed extractors.
 *
 * <p>Digits are the decimal digits of every script, the Unicode category {@code Nd}, so
 * Arabic-Indic, Devanagari or fullwidth digits read like ASCII ones; the normalized value
 * is always written in ASCII digits. Which character groups digits and which marks the
 * fraction is the {@link NumberNotation} the scanner is constructed with. Grouping is
 * strict: once a group separator appears, the leading group must have at most three digits
 * and every further group exactly three. Three more groupings are read in both
 * notations:</p>
 * <ul>
 *   <li>In {@link NumberNotation#LATIN_US}, the Indian lakh and crore groups: one or two
 *   leading digits, groups of two, and a final group of three, as in {@code 12,34,567}.</li>
 *   <li>A grouping space, an apostrophe, or a right single quote between groups of three,
 *   as in {@code 1'234'567}. The grouping spaces are the no-break spaces U+00A0, U+2007
 *   (figure space), and U+202F, and the spaces narrower than a word space: U+2006
 *   (six-per-em), U+2008 (punctuation), U+2009 (thin), and U+200A (hair). Such a number may
 *   mark its fraction with a dot or a comma, since neither groups it.</li>
 *   <li>The Arabic thousands separator U+066C between groups of three and the Arabic
 *   decimal separator U+066B before the fraction.</li>
 * </ul>
 * <p>One number uses one group separator. A scan that stops at another numeric separator
 * directly followed by a digit fails entirely instead of truncating, because the text
 * continues a number this scanner cannot parse, for example {@code 1,2345} in the US
 * notation, a repeated decimal separator, or a European {@code 1.234,56} read in
 * {@link NumberNotation#LATIN_US}. A word space, such as the ASCII space, does not group
 * digits; a word space between a leading group of one to three digits and a group of
 * three fails the scan too, since the text may be a number typed with spaces between its
 * groups and the leading group alone would be a partial value.</p>
 *
 * <p>One Unicode whitespace character separates a number from a following scale word. A
 * scientific-notation exponent, {@code e} or {@code E} with an optional sign ({@code +},
 * {@code -}, or the minus sign U+2212) and at most three digits, scales the value by a
 * power of ten, as in {@code 2.5e-3}; no scale marker may follow it, and a separator
 * before the marker or a second exponent rejects the scan. With scaling enabled, an
 * immediate suffix ({@code k}, {@code m}, {@code b}, {@code bn}) or a following word
 * ({@code thousand} to {@code trillion}) multiplies the value, and an immediate letter
 * that is no scale marker invalidates the scan entirely.</p>
 *
 * @since 3.0.0
 */
@Internal
public final class NumberScan {

  /** The sentinel returned by {@link #codePointAt(CharSequence, int)} out of bounds. */
  public static final int NO_CODE_POINT = -1;

  /** The Arabic decimal separator, U+066B. */
  private static final char ARABIC_DECIMAL_SEPARATOR = '\u066B';

  /** The Arabic thousands separator, U+066C. */
  private static final char ARABIC_GROUP_SEPARATOR = '\u066C';

  /** The first code point of the Unicode Halfwidth and Fullwidth Forms block. */
  private static final char FORMS_BLOCK_START = '\uFF00';

  /** The last code point of the Unicode Halfwidth and Fullwidth Forms block. */
  private static final char FORMS_BLOCK_END = '\uFFEF';

  /** The six-per-em space, U+2006, one of the spaces narrower than a word space. */
  private static final char SIX_PER_EM_SPACE = '\u2006';

  /** The punctuation space, U+2008, as wide as a period, used to align digits. */
  private static final char PUNCTUATION_SPACE = '\u2008';

  /** The thin space, U+2009, which ISO 80000-1 recommends between digit groups. */
  private static final char THIN_SPACE = '\u2009';

  /** The hair space, U+200A, the narrowest Unicode space. */
  private static final char HAIR_SPACE = '\u200A';

  /** The Unicode minus sign, U+2212, which some locales write before negative numbers. */
  private static final char MINUS_SIGN = '\u2212';

  /** The Arabic percent sign, U+066A, which Arabic text writes after its digits. */
  private static final char ARABIC_PERCENT_SIGN = '\u066A';

  /** The most digits an exponent may have, which bounds the size of the value. */
  private static final int MAX_EXPONENT_DIGITS = 3;

  /** The length of the longest recognized scale word, {@code thousand} and {@code trillion}. */
  private static final int MAX_SCALE_WORD_LENGTH = 8;

  private final NumberNotation notation;

  /**
   * Initializes a scanner for one written convention.
   *
   * @param notation The convention the text groups digits and marks fractions in. Must
   *                 not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code notation} is {@code null}.
   */
  public NumberScan(NumberNotation notation) {
    this.notation = ParamChecks.requireNonNullArg(notation, "notation");
  }

  /**
   * The result of one scan: the normalized value and the exclusive end offset.
   *
   * @param value The normalized numeric value. Never {@code null}.
   * @param end The exclusive offset of the first character after the number.
   */
  public record Result(BigDecimal value, int end) {
  }

  /**
   * Folds the characters of the Unicode Halfwidth and Fullwidth Forms block to their
   * compatibility form (NFKC), so a fullwidth digit, separator, sign, letter, or currency
   * symbol reads like its ASCII or narrow counterpart: {@code \uFF11\uFF0C\uFF10\uFF10\uFF10}
   * becomes {@code 1,000} and {@code \uFFE5} the yen sign U+00A5. Every folded character
   * is one UTF-16 code unit, like the character it replaces, so an offset into the folded
   * text is the same offset into {@code text}. The fullwidth macron, whose compatibility
   * form is two characters, is kept.
   *
   * @param text The text to fold. Must not be {@code null}.
   * @return The folded text, or {@code text} itself when it holds no such form. Never
   *         {@code null}.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  public CharSequence foldWidths(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    for (int i = 0; i < text.length(); i++) {
      if (widthForm(text.charAt(i))) {
        return CharClass.substitute(text, this::narrowForm);
      }
    }
    return text;
  }

  /**
   * Checks for a character of the Halfwidth and Fullwidth Forms block, U+FF00 to U+FFEF.
   * The block lies in the Basic Multilingual Plane, so no surrogate is in it.
   *
   * @param cp The code point or UTF-16 code unit to classify.
   * @return {@code true} if {@code cp} is in the block.
   */
  private boolean widthForm(int cp) {
    return cp >= FORMS_BLOCK_START && cp <= FORMS_BLOCK_END;
  }

  /**
   * Maps one code point of the Halfwidth and Fullwidth Forms block to its compatibility
   * form.
   *
   * @param cp The code point to fold.
   * @return The one-character compatibility form, or {@code null} to keep {@code cp}.
   */
  private String narrowForm(int cp) {
    if (!widthForm(cp)) {
      return null;
    }
    final String folded = Normalizer.normalize(Character.toString(cp), Normalizer.Form.NFKC);
    return folded.length() == 1 ? folded : null;
  }

  /**
   * Scans a number starting at a position.
   *
   * @param text The text to scan. Must not be {@code null}.
   * @param start The offset of the first digit.
   * @param applyScale {@code true} to consume and apply scale markers, in which case an
   *                   immediate letter that is no scale marker fails the scan;
   *                   {@code false} to stop after the decimal part.
   * @return The scanned {@link Result}, with a dot decimal
   *         separator, or {@code null} when no number starts at {@code start}, the scan
   *         stops at another separator directly followed by a digit, an immediate
   *         letter suffix is not a scale marker, or the exponent is malformed.
   */
  public Result parse(CharSequence text, int start, boolean applyScale) {
    final StringBuilder normalized = new StringBuilder();
    int i = appendDigits(text, start, normalized);
    if (i == start) {
      return null;
    }
    final char separator = charAt(text, i);
    boolean spaceGrouped = false;
    if (normalized.length() <= 3) {
      if (separator == notation.groupSeparator() && groupOfThree(text, i + 1)) {
        while (charAt(text, i) == separator && groupOfThree(text, i + 1)) {
          i = appendDigits(text, i + 1, normalized);
        }
      } else if (separator == notation.groupSeparator() && notation == NumberNotation.LATIN_US
          && normalized.length() <= 2 && groupOfTwo(text, i + 1)) {
        i = indianGroups(text, i, normalized);
        if (i < 0) {
          return null;
        }
      } else if (unambiguousGroupSeparator(separator) && groupOfThree(text, i + 1)) {
        while (charAt(text, i) == separator && groupOfThree(text, i + 1)) {
          i = appendDigits(text, i + 1, normalized);
        }
        spaceGrouped = true;
      } else if (wordSpace(separator) && groupOfThree(text, i + 1)) {
        // Text typed on a keyboard may group with word spaces, and reading only the
        // leading group would report a partial value.
        return null;
      }
    }
    final char mark = charAt(text, i);
    if ((mark == notation.decimalSeparator() || mark == ARABIC_DECIMAL_SEPARATOR
        || (spaceGrouped && (mark == '.' || mark == ',')))
        && Character.isDigit(codePointAt(text, i + 1))) {
      normalized.append('.');
      i = appendDigits(text, i + 1, normalized);
    }
    if (numericSeparator(charAt(text, i)) && Character.isDigit(codePointAt(text, i + 1))) {
      // Another separator followed by a digit continues the malformed number. Returning
      // a valid prefix here would let a typed extractor report the wrong value.
      return null;
    }
    if (numericSeparator(charAt(text, i)) && exponentAt(text, i + 1)) {
      return null;
    }
    final BigDecimal value = new BigDecimal(normalized.toString());
    if (exponentAt(text, i)) {
      return exponent(text, i, value, applyScale);
    }
    return applyScale ? parseScale(text, i, value) : new Result(value, i);
  }

  /**
   * Reads the Indian lakh and crore groups behind one or two leading digits: groups of two
   * digits, then a final group of three, as in {@code 12,34,567}.
   *
   * @param text The text being scanned.
   * @param index The offset of the first group separator.
   * @param normalized The buffer receiving the ASCII digits.
   * @return The exclusive end offset of the final group, or {@code -1} when the groups of
   *         two end without a group of three.
   */
  private int indianGroups(CharSequence text, int index, StringBuilder normalized) {
    final char group = notation.groupSeparator();
    int i = index;
    while (charAt(text, i) == group && groupOfTwo(text, i + 1)) {
      i = appendDigits(text, i + 1, normalized);
    }
    if (charAt(text, i) != group || !groupOfThree(text, i + 1)) {
      return -1;
    }
    return appendDigits(text, i + 1, normalized);
  }

  /**
   * Reads a scientific-notation exponent and applies it to the mantissa. No scale marker
   * may follow an exponent, so {@code 1e3k} is no number.
   *
   * @param text The text being scanned.
   * @param marker The offset of the {@code e} or {@code E}.
   * @param mantissa The value scanned before the marker.
   * @param applyScale {@code true} if the caller reads scale markers, in which case a
   *                   letter directly behind the exponent fails the scan.
   * @return The scaled {@link Result}, or {@code null} when the exponent has more than
   *         {@value #MAX_EXPONENT_DIGITS} digits or a letter follows it.
   */
  private Result exponent(CharSequence text, int marker, BigDecimal mantissa,
      boolean applyScale) {
    int i = marker + 1;
    final boolean negative = minusAt(text, i);
    if (negative || charAt(text, i) == '+') {
      i++;
    }
    final StringBuilder digits = new StringBuilder();
    final int end = appendDigits(text, i, digits);
    if (end - i > MAX_EXPONENT_DIGITS || (applyScale && Character.isLetter(codePointAt(text, end)))) {
      return null;
    }
    final int power = Integer.parseInt(digits.toString());
    final BigDecimal value = mantissa.scaleByPowerOfTen(negative ? -power : power);
    return new Result(value.scale() < 0 ? value.setScale(0) : value, end);
  }

  /**
   * Detects a numeric continuation after a separator, a word space, or an exponent marker.
   * This excludes partial mentions such as the final {@code 000} in {@code 1,00,000} or in
   * {@code 1 000}, or the signed exponent in {@code 1e-3}. A group of three behind a word
   * space continues a number only when one to three digits stand before the space, so the
   * {@code 100} of {@code 2026 100} starts a number of its own.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The candidate start offset.
   * @return {@code true} if a number starting at {@code index} would continue an earlier
   *         one.
   */
  public boolean continuesNumber(CharSequence text, int index) {
    final char before = charAt(text, index - 1);
    if (numericSeparator(before) && digitBefore(text, index - 1)) {
      return true;
    }
    if (wordSpace(before) && groupOfThree(text, index) && groupBefore(text, index - 1)) {
      return true;
    }
    final int exponent = index - (before == '+' || minusAt(text, index - 1) ? 2 : 1);
    final char marker = charAt(text, exponent);
    if (marker != 'e' && marker != 'E') {
      return false;
    }
    final char mantissaEnd = charAt(text, exponent - 1);
    return digitBefore(text, exponent)
        || ((mantissaEnd == notation.groupSeparator() || mantissaEnd == notation.decimalSeparator())
            && digitBefore(text, exponent - 1));
  }

  /**
   * Checks whether one to three decimal digits, not preceded by a further digit, end at a
   * position: a leading group or a group of a number grouped with spaces.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The exclusive end offset of the candidate group.
   * @return {@code true} if a run of one to three digits ends at {@code index}.
   */
  private boolean groupBefore(CharSequence text, int index) {
    int i = index;
    int digits = 0;
    while (digitBefore(text, i) && digits <= 3) {
      i -= Character.charCount(Character.codePointBefore(text, i));
      digits++;
    }
    return digits >= 1 && digits <= 3;
  }

  /**
   * Checks whether the code point ending at a position is a decimal digit.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The exclusive end offset of the candidate digit.
   * @return {@code true} if a decimal digit ends at {@code index}.
   */
  private boolean digitBefore(CharSequence text, int index) {
    return index > 0 && index <= text.length() && Character.isDigit(Character.codePointBefore(text, index));
  }

  /**
   * Copies a run of decimal digits, of any script, to the normalized buffer as ASCII
   * digits.
   *
   * @param text The text being scanned. Must not be {@code null}.
   * @param start The offset of the first candidate digit.
   * @param normalized The buffer receiving the ASCII digits.
   * @return The exclusive end offset of the run, equal to {@code start} when no digit
   *         starts there.
   */
  private int appendDigits(CharSequence text, int start, StringBuilder normalized) {
    int i = start;
    int cp = codePointAt(text, i);
    while (Character.isDigit(cp)) {
      normalized.append((char) ('0' + Character.digit(cp, 10)));
      i += Character.charCount(cp);
      cp = codePointAt(text, i);
    }
    return i;
  }

  /**
   * Checks for an ASCII exponent marker followed by an optional sign and digits.
   *
   * @param text The text being scanned.
   * @param start The candidate exponent marker offset.
   * @return Whether a scientific-notation exponent starts at the offset.
   */
  private boolean exponentAt(CharSequence text, int start) {
    final char marker = charAt(text, start);
    if (marker != 'e' && marker != 'E') {
      return false;
    }
    final boolean signed = charAt(text, start + 1) == '+' || minusAt(text, start + 1);
    return Character.isDigit(codePointAt(text, start + (signed ? 2 : 1)));
  }

  /**
   * Identifies a group separator that no notation uses as a decimal mark: a grouping
   * space, an apostrophe, a right single quote, or the Arabic thousands separator.
   *
   * @param separator The character between digits.
   * @return Whether the character can only group digits.
   */
  private boolean unambiguousGroupSeparator(char separator) {
    return switch (separator) {
      case '\'', '\u2019', ARABIC_GROUP_SEPARATOR -> true;
      default -> groupingSpace(separator);
    };
  }

  /**
   * Identifies a space that groups digits: a no-break space as {@link UnicodeWhitespace}
   * classifies it (U+00A0, the figure space U+2007, and the narrow U+202F), or a space
   * narrower than a word space, the six-per-em, punctuation, thin, or hair space.
   *
   * @param c The character between digits.
   * @return Whether the character is a grouping space.
   */
  private boolean groupingSpace(char c) {
    return switch (c) {
      case SIX_PER_EM_SPACE, PUNCTUATION_SPACE, THIN_SPACE, HAIR_SPACE -> true;
      default -> UnicodeWhitespace.byCodePoint(c)
          .map(UnicodeWhitespace.WhitespaceCharacter::isNonBreaking).orElse(false);
    };
  }

  /**
   * Identifies a word space: a Unicode space separator (category {@code Zs}) that is no
   * grouping space, such as the ASCII, en, em, or ideographic space. A tab or a line break
   * is no word space; it separates table cells and lines.
   *
   * @param c The character to classify.
   * @return Whether the character is a word space.
   */
  private boolean wordSpace(char c) {
    return Character.getType(c) == Character.SPACE_SEPARATOR && !groupingSpace(c);
  }

  /**
   * Identifies every character that separates digits inside one number: the notation's
   * own two, the dot and the comma, the unambiguous group separators, and the Arabic
   * decimal separator.
   *
   * @param separator The character between digits.
   * @return Whether the character continues a number when a digit follows it.
   */
  private boolean numericSeparator(char separator) {
    return separator == '.' || separator == ',' || separator == ARABIC_DECIMAL_SEPARATOR
        || unambiguousGroupSeparator(separator);
  }

  /**
   * Applies an immediate suffix scale or a following scale word.
   *
   * @param text The text being scanned.
   * @param end The exclusive offset behind the digits scanned so far.
   * @param value The value scanned so far.
   * @return The scaled {@link Result}, the unscaled one when no scale marker follows, or
   *         {@code null} when an immediate letter suffix is not a scale marker.
   */
  private Result parseScale(CharSequence text, int end, BigDecimal value) {
    final int suffix = codePointAt(text, end);
    if (Character.isLetter(suffix)) {
      final boolean bn = (suffix == 'b' || suffix == 'B')
          && (charAt(text, end + 1) == 'n' || charAt(text, end + 1) == 'N');
      final int suffixEnd = end + (bn ? 2 : 1);
      final long scale = switch (suffix) {
        case 'k', 'K' -> 1_000L;
        case 'm', 'M' -> 1_000_000L;
        case 'b', 'B' -> 1_000_000_000L;
        default -> 0L;
      };
      if (scale == 0L || !boundaryAfter(text, suffixEnd)) {
        return null;
      }
      return new Result(value.multiply(BigDecimal.valueOf(scale)), suffixEnd);
    }
    if (whitespaceAt(text, end)) {
      final Result worded = parseScaleWord(text, end + 1, value);
      if (worded != null) {
        return worded;
      }
    }
    return new Result(value, end);
  }

  /**
   * Parses a scale word after the number; absence is not an error.
   *
   * @param text The text being scanned.
   * @param start The offset of the first letter of the candidate scale word.
   * @param value The value scanned so far.
   * @return The scaled {@link Result}, or {@code null} when no scale word starts at
   *         {@code start}.
   */
  private Result parseScaleWord(CharSequence text, int start, BigDecimal value) {
    final int end = wordEnd(text, start, MAX_SCALE_WORD_LENGTH);
    if (end < 0) {
      return null;
    }
    final long scale = switch (StringUtil.toLowerCase(text.subSequence(start, end))) {
      case "thousand" -> 1_000L;
      case "million" -> 1_000_000L;
      case "billion" -> 1_000_000_000L;
      case "trillion" -> 1_000_000_000_000L;
      default -> 0L;
    };
    if (scale == 0L) {
      return null;
    }
    return new Result(value.multiply(BigDecimal.valueOf(scale)), end);
  }

  /**
   * Scans a Unicode letter token with a UTF-16 length limit.
   *
   * @param text The text being scanned. Must not be {@code null}.
   * @param start The offset of the first candidate letter.
   * @param maxLength The maximum run length in UTF-16 code units.
   * @return The exclusive end offset, or {@code -1} for an empty or overlong token,
   *         or a token followed by a number, combining mark, or identifier connector.
   */
  public int wordEnd(CharSequence text, int start, int maxLength) {
    int i = start;
    while (Character.isLetter(codePointAt(text, i)) && i - start < maxLength) {
      i += Character.charCount(codePointAt(text, i));
    }
    return i == start || i - start > maxLength || !boundaryAfter(text, i) ? -1 : i;
  }

  /**
   * Checks whether exactly two digits, not followed by a third, start at a position.
   *
   * @param text The text being scanned.
   * @param start The offset of the first digit of the candidate group.
   * @return {@code true} if a complete group of two digits starts at {@code start}.
   */
  private boolean groupOfTwo(CharSequence text, int start) {
    final int first = codePointAt(text, start);
    if (!Character.isDigit(first)) {
      return false;
    }
    final int second = codePointAt(text, start + Character.charCount(first));
    return Character.isDigit(second) && !Character.isDigit(
        codePointAt(text, start + Character.charCount(first) + Character.charCount(second)));
  }

  /**
   * Checks whether exactly three digits, not followed by a fourth, start at a position.
   *
   * @param text The text being scanned.
   * @param start The offset of the first digit of the candidate group.
   * @return {@code true} if a complete group of three digits starts at {@code start}.
   */
  private boolean groupOfThree(CharSequence text, int start) {
    int i = start;
    for (int count = 0; count < 3; count++) {
      final int cp = codePointAt(text, i);
      if (!Character.isDigit(cp)) {
        return false;
      }
      i += Character.charCount(cp);
    }
    return !Character.isDigit(codePointAt(text, i));
  }

  /**
   * Checks whether the preceding character allows a match to start here. Combining
   * marks are classified with the preceding base character.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The candidate start offset.
   * @return {@code true} if a match may start at {@code index}.
   */
  public boolean boundaryBefore(CharSequence text, int index) {
    return !wordContinuation(baseCodePointBefore(text, index));
  }

  /**
   * Checks for a minus sign at a position: the ASCII hyphen-minus or the Unicode minus
   * sign U+2212.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The offset to read.
   * @return {@code true} if a minus sign is at {@code index}.
   */
  public boolean minusAt(CharSequence text, int index) {
    final char c = charAt(text, index);
    return c == '-' || c == MINUS_SIGN;
  }

  /**
   * Identifies a percent sign: the ASCII {@code %} or the Arabic percent sign U+066A.
   *
   * @param cp The code point to classify.
   * @return {@code true} if {@code cp} is a percent sign.
   */
  public boolean percentSign(int cp) {
    return cp == '%' || cp == ARABIC_PERCENT_SIGN;
  }

  /**
   * Checks whether a minus sign at the position may open a negative amount: the
   * position is at the text start or the preceding base character could not have ended a
   * numeric mention. A letter, a digit, a currency symbol, or a percent sign before
   * the minus makes it a range or prose hyphen, so {@code 50\u20AC-60\u20AC} (euro
   * signs) and {@code 5%-10%}, with either percent sign, read as two positive mentions
   * rather than one positive
   * and one negated one. Combining marks use the preceding base character's category.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The offset of the minus sign.
   * @return {@code true} if a negative amount may start at {@code index}.
   */
  public boolean signBoundaryBefore(CharSequence text, int index) {
    final int cp = baseCodePointBefore(text, index);
    return !wordContinuation(cp)
        && Character.getType(cp) != Character.CURRENCY_SYMBOL
        && !percentSign(cp);
  }

  /**
   * Checks whether a match may end here: the position is at the text end or the code
   * point at it is not a letter, number, combining mark, or identifier connector.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The candidate exclusive end offset.
   * @return {@code true} if a match may end at {@code index}.
   */
  public boolean boundaryAfter(CharSequence text, int index) {
    final int cp = codePointAt(text, index);
    return cp == NO_CODE_POINT || !wordContinuation(cp);
  }

  /**
   * Reads the preceding code point after skipping combining marks.
   *
   * @param text The text being scanned. Must not be {@code null}.
   * @param index The UTF-16 offset between zero and the text length, inclusive.
   * @return The preceding non-mark code point, or {@link #NO_CODE_POINT} if unavailable.
   */
  public int baseCodePointBefore(CharSequence text, int index) {
    int previous = index;
    while (previous > 0) {
      final int cp = Character.codePointBefore(text, previous);
      if (!combiningMark(cp)) {
        return cp;
      }
      previous -= Character.charCount(cp);
    }
    return NO_CODE_POINT;
  }

  /**
   * Tests the Unicode nonspacing, spacing, and enclosing mark categories.
   *
   * @param cp The code point to classify.
   * @return Whether the code point is a combining mark.
   */
  private boolean combiningMark(int cp) {
    return switch (Character.getType(cp)) {
      case Character.NON_SPACING_MARK, Character.COMBINING_SPACING_MARK,
          Character.ENCLOSING_MARK -> true;
      default -> false;
    };
  }

  /**
   * Identifies characters that cannot be discarded from a numeric or word token.
   *
   * @param cp The code point at a candidate boundary.
   * @return Whether the code point continues a token.
   */
  private boolean wordContinuation(int cp) {
    if (Character.isLetterOrDigit(cp) || combiningMark(cp)) {
      return true;
    }
    return switch (Character.getType(cp)) {
      case Character.LETTER_NUMBER, Character.OTHER_NUMBER,
          Character.CONNECTOR_PUNCTUATION -> true;
      default -> false;
    };
  }

  /**
   * Checks for the one-character gap between the parts of a mention: a code unit with the
   * Unicode {@code White_Space} property, so a no-break, thin, or ideographic space or a
   * tab separates like an ASCII space. Out of bounds counts as whitespace, matching the
   * {@link #charAt(CharSequence, int)} sentinel; the following part then fails to scan.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The offset to read.
   * @return {@code true} if the char at {@code index} is whitespace or out of bounds.
   */
  public boolean whitespaceAt(CharSequence text, int index) {
    return StringUtil.isUnicodeWhitespace(charAt(text, index));
  }

  /**
   * Reads the char at a position, returning a space as an out-of-bounds sentinel so
   * scan loops need no per-step bounds checks.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The offset to read.
   * @return The char at {@code index}, or a space when out of bounds.
   */
  public char charAt(CharSequence text, int index) {
    return index >= 0 && index < text.length() ? text.charAt(index) : ' ';
  }

  /**
   * Reads the code point at a position.
   *
   * @param text The text. Must not be {@code null}.
   * @param index The offset to read.
   * @return The code point at {@code index}, or {@link #NO_CODE_POINT} when out of
   *         bounds.
   */
  public int codePointAt(CharSequence text, int index) {
    return index >= 0 && index < text.length()
        ? Character.codePointAt(text, index) : NO_CODE_POINT;
  }
}
