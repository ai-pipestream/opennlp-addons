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

package opennlp.tools.quantity;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.extraction.NumberNotation;
import opennlp.tools.extraction.NumberScan;
import opennlp.tools.money.CursorMoneyExtractor;
import opennlp.tools.money.MoneyAmount;
import opennlp.tools.money.MoneyExtractor;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * A model-free {@link QuantityExtractor} recognizing numbers with a percent marker or
 * a unit token, without regular expressions.
 *
 * <p>Recognized forms: percentages as {@code 50%}, {@code 3.5 %}, or {@code 50 percent},
 * or with the Arabic percent sign U+066A (all reported with the unit {@code %}); unit quantities with the unit immediately
 * attached ({@code 2.5km}) or separated by one whitespace character ({@code 80 kg});
 * and an optional leading minus, a hyphen-minus or the minus sign U+2212. Digit grouping
 * follows the shared strict rule. A number grouped in a way the scanner cannot parse, for
 * example {@code 1,2345} in the US notation, is rejected entirely rather than truncated
 * to a wrong value, and the separator-adjoined tail of such a number never seeds a
 * mention of its own. A bare number without a percent marker or unit is never a
 * quantity.</p>
 *
 * <p>Fullwidth forms read like their ASCII counterparts, as
 * {@link NumberScan#foldWidths(CharSequence)} folds them: {@code \uFF15\uFF10\uFF05} is
 * 50 % and {@code \uFF13\uFF4B\uFF47} is 3 kg. The reported unit is the ASCII form, and
 * a custom unit given in fullwidth letters is folded the same way.</p>
 *
 * <p>Numbers are read in one {@link NumberNotation}, {@link NumberNotation#LATIN_US} by
 * default, so {@code 1,250 GB} is a little over a thousand gigabytes. A document written
 * in the European convention is read by an extractor built for it, in which
 * {@code 1.250 GB} means the same. Inputs valid in both notations are interpreted using
 * the selected one; invalid grouping is rejected.</p>
 *
 * <p>Units are matched exactly, case-sensitively, against a curated default set of
 * common measurement tokens; ambiguous English words such as {@code in} are deliberately
 * excluded. Callers extend or replace the set through
 * {@link #CursorQuantityExtractor(Set)}. A unit token is Unicode letters, optionally
 * followed by a superscript exponent, as in the default area unit {@code m\u00B2} or a
 * custom {@code s\u207B\u00B9}; an exponent in ASCII digits, as in {@code m2}, is not
 * read. No unit conversion is performed.</p>
 *
 * <p>Currency amounts recognized by {@link CursorMoneyExtractor} with the default symbol
 * table and the selected number notation take precedence over quantities, including
 * custom units. Thus {@code $3m} is not reported as 3 meters. Currency amounts are scanned
 * first; a forward quantity scan then excludes overlapping spans. A number attached to
 * any other Unicode currency sign (category {@code Sc}), directly or after one whitespace
 * character before it or directly behind its unit, is no quantity either, so a regional
 * symbol or a sign without an ISO 4217 code never turns a scale suffix into meters.</p>
 *
 * <p>The extractor holds no per-call state and is safe to share between threads.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class CursorQuantityExtractor implements QuantityExtractor {

  private static final Set<String> DEFAULT_UNITS = Set.of(
      "km", "m", "cm", "mm", "nm", "mi", "ft", "yd",
      "kg", "g", "mg", "t", "lb", "lbs", "oz",
      "L", "mL", "ml",
      "ms", "ns", "min", "hr",
      "KB", "MB", "GB", "TB", "PB",
      "Hz", "kHz", "MHz", "GHz",
      "kW", "MW", "GW", "kWh",
      "mph", "kph",
      "mm\u00B2", "cm\u00B2", "m\u00B2", "km\u00B2", "ft\u00B2",
      "cm\u00B3", "m\u00B3");

  private static final String PERCENT = "%";
  private static final String PERCENT_WORD = "percent";

  private static final int MAX_UNIT_LENGTH = 6;

  /**
   * How many letters a candidate unit token may have before the scan gives up: one more
   * than {@link #PERCENT_WORD}, the longest token that is not a unit from the set.
   */
  private static final int MAX_TOKEN_LENGTH = 8;

  /** The superscript minus, U+207B, which opens a negative unit exponent. */
  private static final char SUPERSCRIPT_MINUS = '\u207B';

  /** The superscript plus, U+207A. */
  private static final char SUPERSCRIPT_PLUS = '\u207A';

  private final Set<String> units;

  private final NumberNotation notation;
  /** The number scanner for the configured notation. */
  private final NumberScan scan;

  private final MoneyExtractor moneyExtractor;

  /**
   * Initializes the extractor with the default unit set and
   * {@link NumberNotation#LATIN_US}.
   */
  public CursorQuantityExtractor() {
    this(DEFAULT_UNITS, NumberNotation.LATIN_US);
  }

  /**
   * Initializes the extractor with the default unit set and a number notation.
   *
   * @param notation The written convention numbers group digits and mark fractions in.
   *                 Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code notation} is {@code null}.
   */
  public CursorQuantityExtractor(NumberNotation notation) {
    this(DEFAULT_UNITS, notation);
  }

  /**
   * Initializes the extractor with a custom unit set and {@link NumberNotation#LATIN_US}.
   *
   * @param units The unit tokens to recognize, matched exactly and case-sensitively.
   *              Must not be {@code null} or empty, and no token may be {@code null},
   *              empty, longer than six UTF-16 code units, or anything but Unicode
   *              letters with an optional superscript exponent.
   * @throws IllegalArgumentException Thrown if the set is {@code null}, empty, or
   *         contains an invalid token.
   */
  public CursorQuantityExtractor(Set<String> units) {
    this(units, NumberNotation.LATIN_US);
  }

  /**
   * Initializes the extractor with a custom unit set and a number notation.
   *
   * @param units The unit tokens to recognize, matched exactly and case-sensitively.
   *              Must not be {@code null} or empty, and no token may be {@code null},
   *              empty, longer than six UTF-16 code units, or anything but Unicode
   *              letters with an optional superscript exponent.
   * @param notation The written convention numbers group digits and mark fractions in.
   *                 Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if the set is {@code null}, empty, contains
   *         an invalid token, or {@code notation} is {@code null}.
   */
  public CursorQuantityExtractor(Set<String> units, NumberNotation notation) {
    ParamChecks.requireNonEmpty(units, "units");
    ParamChecks.requireNonNullArg(notation, "notation");
    this.notation = notation;
    this.scan = new NumberScan(notation);
    for (final String unit : units) {
      if (!validUnit(unit)) {
        throw new IllegalArgumentException("not a valid unit token: " + unit);
      }
    }
    final Set<String> folded = new HashSet<>();
    for (final String unit : units) {
      folded.add(scan.foldWidths(unit).toString());
    }
    this.units = Set.copyOf(folded);
    this.moneyExtractor = new CursorMoneyExtractor(notation);
  }

  /**
   * Checks whether a token can be consumed by the unit scanner.
   *
   * @param unit The candidate token, or {@code null}.
   * @return {@code true} if the token is non-empty, no longer than the configured limit,
   *         and one unit token as {@link #unitEnd(CharSequence, int)} reads it.
   */
  private boolean validUnit(String unit) {
    return unit != null && !unit.isEmpty() && unit.length() <= MAX_UNIT_LENGTH
        && unitEnd(unit, 0) == unit.length();
  }

  /**
   * Scans a unit token: Unicode letters, optionally followed by a superscript exponent of
   * an optional superscript minus or plus and superscript digits, as in {@code m\u00B2} or
   * {@code s\u207B\u00B9}.
   *
   * @param text The text being scanned.
   * @param start The offset of the first candidate letter.
   * @return The exclusive end offset, or {@code -1} when no letter starts at
   *         {@code start}, the letters run past {@link #MAX_TOKEN_LENGTH}, or a letter,
   *         number, combining mark, or identifier connector follows the token.
   */
  private int unitEnd(CharSequence text, int start) {
    int i = start;
    while (Character.isLetter(scan.codePointAt(text, i)) && i - start < MAX_TOKEN_LENGTH) {
      i += Character.charCount(scan.codePointAt(text, i));
    }
    if (i == start) {
      return -1;
    }
    final char sign = scan.charAt(text, i);
    final int digits = sign == SUPERSCRIPT_MINUS || sign == SUPERSCRIPT_PLUS ? i + 1 : i;
    int exponentEnd = digits;
    while (superscriptDigit(scan.charAt(text, exponentEnd))) {
      exponentEnd++;
    }
    if (exponentEnd > digits) {
      i = exponentEnd;
    }
    return scan.boundaryAfter(text, i) ? i : -1;
  }

  /**
   * Identifies the superscript digits of Unicode: {@code \u00B9}, {@code \u00B2}, and
   * {@code \u00B3} in Latin-1, and U+2070 and U+2074 to U+2079 in the Superscripts and
   * Subscripts block.
   *
   * @param c The character to classify.
   * @return {@code true} if {@code c} is a superscript digit.
   */
  private boolean superscriptDigit(char c) {
    return switch (c) {
      case '\u00B9', '\u00B2', '\u00B3', '\u2070', '\u2074', '\u2075', '\u2076', '\u2077',
          '\u2078', '\u2079' -> true;
      default -> false;
    };
  }

  /**
   * {@inheritDoc}
   *
   * <p>Excludes recognized money spans and returns non-overlapping quantity mentions.</p>
   */
  @Override
  public List<Quantity> extract(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    return scan(scan.foldWidths(text));
  }

  /**
   * Scans width-folded text, whose offsets are those of the original text.
   *
   * @param text The text with fullwidth forms folded. Must not be {@code null}.
   * @return The mentions in text order, non-overlapping. Never {@code null}.
   */
  private List<Quantity> scan(CharSequence text) {
    final List<MoneyAmount> amounts = moneyExtractor.extract(text);
    final List<Quantity> mentions = new ArrayList<>();
    int i = 0;
    int amountIndex = 0;
    while (i < text.length()) {
      while (amountIndex < amounts.size() && amounts.get(amountIndex).span().getEnd() <= i) {
        amountIndex++;
      }
      if (amountIndex < amounts.size() && amounts.get(amountIndex).span().getStart() <= i) {
        i = amounts.get(amountIndex).span().getEnd();
        continue;
      }
      final Quantity mention = matchAt(text, i);
      if (mention != null) {
        if (amountIndex == amounts.size()
            || mention.span().getEnd() <= amounts.get(amountIndex).span().getStart()) {
          mentions.add(mention);
        }
        i = mention.span().getEnd();
      } else {
        i += Character.charCount(Character.codePointAt(text, i));
      }
    }
    return Collections.unmodifiableList(mentions);
  }

  /**
   * Matches a number followed by a percent marker or unit token at one position. A digit
   * that continues a comma-grouped number the scanner rejected never starts a mention,
   * so the tail {@code 00} of {@code 1,00,00 kg} is not read as {@code 0 kg}.
   *
   * @param text The text being scanned.
   * @param start The offset the candidate mention would start at.
   * @return The mention starting at {@code start}, or {@code null} when none matches.
   */
  private Quantity matchAt(CharSequence text, int start) {
    int i = start;
    boolean negative = false;
    if (scan.minusAt(text, i)) {
      negative = true;
      i++;
    }
    if (!Character.isDigit(scan.codePointAt(text, i))
        || scan.continuesNumber(text, i)
        || !(negative ? scan.signBoundaryBefore(text, start)
            : scan.boundaryBefore(text, start))
        || currencySignBefore(text, i)) {
      return null;
    }
    final NumberScan.Result number = scan.parse(text, i, false);
    if (number == null) {
      return null;
    }
    final BigDecimal value = negative ? number.value().negate() : number.value();
    final Unit unit = parseUnit(text, number.end());
    if (unit == null || currencySign(scan.codePointAt(text, unit.end()))) {
      return null;
    }
    return new Quantity(new Span(start, unit.end()), value, unit.token());
  }

  /**
   * Checks for a currency sign directly before a number or one whitespace character
   * before it, the places a symbol-first amount writes its sign, as in {@code \u20BF3m}
   * or {@code \u20BF 3m} (bitcoin sign).
   *
   * @param text The text being scanned.
   * @param digitIndex The offset of the first digit of the number.
   * @return {@code true} if a currency sign precedes the number.
   */
  private boolean currencySignBefore(CharSequence text, int digitIndex) {
    final int signEnd = digitIndex > 0 && scan.whitespaceAt(text, digitIndex - 1)
        ? digitIndex - 1 : digitIndex;
    return currencySign(scan.baseCodePointBefore(text, signEnd));
  }

  /**
   * @param cp The code point to classify, or {@link NumberScan#NO_CODE_POINT}.
   * @return {@code true} if {@code cp} is in the Unicode currency symbol category
   *         {@code Sc}.
   */
  private boolean currencySign(int cp) {
    return Character.getType(cp) == Character.CURRENCY_SYMBOL;
  }

  /**
   * Parses the percent marker or unit token after a number: immediately attached, or
   * separated by exactly one Unicode whitespace character.
   *
   * @param text The text being scanned.
   * @param numberEnd The exclusive offset behind the number.
   * @return The unit, or {@code null} when no percent marker or known unit follows.
   */
  private Unit parseUnit(CharSequence text, int numberEnd) {
    final Unit immediate = unitAt(text, numberEnd);
    if (immediate != null) {
      return immediate;
    }
    if (scan.whitespaceAt(text, numberEnd)) {
      return unitAt(text, numberEnd + 1);
    }
    return null;
  }

  /**
   * Reads a percent sign, the word {@code percent}, or a known unit token at a position.
   *
   * @param text The text being scanned.
   * @param start The offset of the first character of the candidate unit.
   * @return The unit, or {@code null} when {@code start} holds no percent marker and no
   *         known unit token.
   */
  private Unit unitAt(CharSequence text, int start) {
    if (scan.percentSign(scan.codePointAt(text, start))) {
      return scan.boundaryAfter(text, start + 1) ? new Unit(PERCENT, start + 1) : null;
    }
    final int end = unitEnd(text, start);
    if (end < 0) {
      return null;
    }
    final String word = text.subSequence(start, end).toString();
    if (PERCENT_WORD.equals(StringUtil.toLowerCase(word))) {
      return new Unit(PERCENT, end);
    }
    return units.contains(word) ? new Unit(word, end) : null;
  }

  /** An intermediate parse result: the unit token and the exclusive end offset. */
  private record Unit(String token, int end) {
  }
}
