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

package opennlp.tools.money;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Currency;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.extraction.NumberNotation;
import opennlp.tools.extraction.NumberScan;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * A deterministic {@link MoneyExtractor}: a single forward scan over the text, no
 * regular expressions, recognizing the common written money shapes.
 *
 * <p>Recognized forms: a currency symbol before or after the number ({@code $1,234.56},
 * {@code 50\u20AC}, {@code 1.234,56 \u20AC}), an ISO 4217 code before or after the number
 * ({@code USD 100}, {@code 100 USD}), a spelled-out currency word after the number
 * ({@code 1.2 million dollars}), an optional leading minus ({@code -$5},
 * {@code -USD 5}), written as a hyphen-minus or as the minus sign U+2212, and scale
 * markers, either
 * an immediate suffix ({@code $1.2M}, {@code \u00A32.5k}, {@code $3bn}) or a following word
 * ({@code $3 billion}). Digit grouping is validated: once a group separator appears, every
 * further group must have exactly three digits, apart from the Indian lakh and crore
 * groups that {@link NumberScan} reads. An amount grouped in a way the scanner cannot
 * parse, for example {@code 1,2345} in the US notation, is rejected
 * entirely rather than truncated to a wrong value, and the separator-adjoined tail of such
 * a number never seeds a mention of its own. A bare number without a currency marker is
 * never money.</p>
 *
 * <p>A symbol, code, or word may be attached to the number or separated from it by one
 * character with the Unicode {@code White_Space} property, such as the no-break space
 * that German or French puts between an amount and its symbol, as in
 * {@code 1.234,56\u00A0\u20AC}. A symbol behind such a gap that is directly followed by a
 * digit opens the next amount instead, so {@code 2 $5} is five dollars.</p>
 *
 * <p>Amounts are read in one {@link NumberNotation}, {@link NumberNotation#LATIN_US} by
 * default: {@code $1,234.56} is a little over a thousand dollars. A document written in
 * the European convention is read by an extractor built for it, either with the notation
 * given directly or with {@link #forRegion(Locale)}, and then {@code 1.234,56 EUR} is a
 * little over a thousand euros. Inputs valid in both notations are interpreted using
 * the selected one; invalid grouping is rejected.</p>
 *
 * <p>Currency symbols are inherently ambiguous; the default table maps each symbol to
 * the ISO code it most commonly denotes, for example {@code $} to {@code USD}. It holds
 * the dollar, euro, pound, yen, rupee, won, ruble, lira, sheqel, baht, and dong signs and
 * the signs that name one currency only: hryvnia, naira, peso (PHP), tenge, manat (AZN),
 * lari, kip, tugrik, colon (CRC), guarani, cedi, dram, taka, riel, and afghani. Signs
 * shared by several currencies, such as the rupee sign U+20A8 or the rial sign U+FDFC,
 * and signs without an ISO 4217 code, such as the bitcoin sign, are not in the table. Callers
 * working in another convention supply their own mapping through
 * {@link #CursorMoneyExtractor(Map)}. ISO codes are taken from
 * {@link Currency#getAvailableCurrencies()}, except the testing code {@code XTS} and the
 * no-currency code {@code XXX}, which name no amount. Withdrawn codes such as
 * {@code DEM} are still read.</p>
 *
 * <p>English currency words use fixed defaults, including {@code dollar} for USD,
 * {@code rupee} for INR, and {@code pound} for GBP. Singular and plural forms are
 * supported. The words {@code peso}, {@code franc}, {@code krone}, and {@code won}
 * are excluded, as are subunits such as {@code cents}. A trailing {@code sterling} joins
 * the mention, as in {@code 3 pounds sterling}. An unscaled number of pounds in a weight
 * context, such as {@code 3 pounds of flour} or {@code weighs 180 pounds}, names no
 * currency; {@code 3 billion pounds} and {@code 10 pounds each} stay GBP.</p>
 *
 * <p>When the symbol table knows {@code $}, the dollar-prefixed region symbols name their
 * own currency whatever plain {@code $} denotes: {@code HK$}, {@code US$}, {@code A$} and
 * {@code AU$}, {@code C$} and {@code CA$}, {@code NZ$}, {@code S$} and {@code SG$},
 * {@code NT$} and {@code TW$}, {@code MX$}, {@code R$} for the Brazilian real, and
 * {@code Z$}. The prefix must start at a word boundary, so {@code wordA$50} names
 * nothing.</p>
 *
 * <p>Fullwidth forms read like their ASCII and narrow counterparts, as
 * {@link NumberScan#foldWidths(CharSequence)} folds them: {@code \uFF04\uFF11\uFF10\uFF10}
 * is 100 USD, {@code \uFFE5} reads as the yen sign U+00A5, and a fullwidth ISO code
 * names its currency. A symbol table is folded the same way, so the two widths of one
 * symbol always denote one currency.</p>
 *
 * <p>Not recognized: accounting negatives in parentheses and other multi-character
 * symbols such as {@code kr}. A known symbol directly preceded by a Latin letter is read
 * as part of a longer symbol the table does not know and rejected, so {@code FOO$50} and
 * {@code \u00DC$5} yield no mention rather than a wrong one. A symbol directly after
 * prose in another script, such as Chinese or Russian, still matches. The extractor
 * holds no per-call state and is safe to share between threads.</p>
 *
 * @see <a href="https://www.iso.org/iso-4217-currency-codes.html">ISO 4217</a>
 * @since 3.0.0
 */
@ThreadSafe
public final class CursorMoneyExtractor implements MoneyExtractor {

  private static final String USD = "USD";
  private static final String EUR = "EUR";
  private static final String GBP = "GBP";
  private static final String JPY = "JPY";
  private static final String INR = "INR";
  private static final String RUB = "RUB";
  private static final String ILS = "ILS";
  private static final String THB = "THB";
  private static final String CNY = "CNY";
  private static final String AUD = "AUD";
  private static final String CAD = "CAD";
  private static final String SGD = "SGD";
  private static final String TWD = "TWD";

  /** The currency words of sterling, which also name a weight. */
  private static final String POUND = "pound";
  private static final String POUNDS = "pounds";
  private static final String STERLING = "sterling";

  private static final Map<Integer, String> DEFAULT_SYMBOLS = Map.ofEntries(
      Map.entry((int) '$', USD),
      Map.entry(0x20AC, EUR),   // euro sign
      Map.entry(0x00A3, GBP),   // pound sign
      Map.entry(0x00A5, JPY),   // yen sign
      Map.entry(0x20B9, INR),   // rupee sign
      Map.entry(0x20A9, "KRW"),   // won sign
      Map.entry(0x20BD, RUB),   // ruble sign
      Map.entry(0x20BA, "TRY"),   // lira sign
      Map.entry(0x20AA, ILS),   // sheqel sign
      Map.entry(0x0E3F, THB),   // baht sign
      Map.entry(0x20AB, "VND"),   // dong sign
      Map.entry(0x20B4, "UAH"),   // hryvnia sign
      Map.entry(0x20A6, "NGN"),   // naira sign
      Map.entry(0x20B1, "PHP"),   // peso sign
      Map.entry(0x20B8, "KZT"),   // tenge sign
      Map.entry(0x20BC, "AZN"),   // manat sign
      Map.entry(0x20BE, "GEL"),   // lari sign
      Map.entry(0x20AD, "LAK"),   // kip sign
      Map.entry(0x20AE, "MNT"),   // tugrik sign
      Map.entry(0x20A1, "CRC"),   // colon sign
      Map.entry(0x20B2, "PYG"),   // guarani sign
      Map.entry(0x20B5, "GHS"),   // cedi sign
      Map.entry(0x058F, "AMD"),   // Armenian dram sign
      Map.entry(0x09F3, "BDT"),   // Bengali rupee sign, the taka
      Map.entry(0x17DB, "KHR"),   // Khmer riel sign
      Map.entry(0x060B, "AFN"));  // Afghani sign

  /**
   * English currency words mapped to their conventional default ISO 4217 code. See the
   * class documentation for deliberate omissions and ambiguities.
   */
  private static final Map<String, String> CURRENCY_WORDS = Map.ofEntries(
      Map.entry("dollar", USD),
      Map.entry("dollars", USD),
      Map.entry("euro", EUR),
      Map.entry("euros", EUR),
      Map.entry(POUND, GBP),
      Map.entry(POUNDS, GBP),
      Map.entry(STERLING, GBP),
      Map.entry("yen", JPY),
      Map.entry("rupee", INR),
      Map.entry("rupees", INR),
      Map.entry("yuan", CNY),
      Map.entry("renminbi", CNY),
      Map.entry("ruble", RUB),
      Map.entry("rubles", RUB),
      Map.entry("rouble", RUB),
      Map.entry("roubles", RUB),
      Map.entry("shekel", ILS),
      Map.entry("shekels", ILS),
      Map.entry("baht", THB));

  /**
   * The letters of the dollar-prefixed region symbols, mapped to the currency each
   * denotes by convention. The symbol is the prefix followed by {@code $}.
   */
  private static final Map<String, String> DOLLAR_PREFIXES = Map.ofEntries(
      Map.entry("A", AUD),
      Map.entry("AU", AUD),
      Map.entry("C", CAD),
      Map.entry("CA", CAD),
      Map.entry("HK", "HKD"),
      Map.entry("MX", "MXN"),
      Map.entry("NT", TWD),
      Map.entry("NZ", "NZD"),
      Map.entry("R", "BRL"),
      Map.entry("S", SGD),
      Map.entry("SG", SGD),
      Map.entry("TW", TWD),
      Map.entry("US", USD),
      Map.entry("Z", "ZWL"));

  /** The length of the longest dollar prefix. */
  private static final int MAX_DOLLAR_PREFIX_LENGTH = 2;

  /** The length of the longest currency word, {@code sterling} and {@code renminbi}. */
  private static final int MAX_CURRENCY_WORD_LENGTH = 8;

  /** The parameter name of the symbol table. */
  private static final String SYMBOL_CURRENCIES = "symbolCurrencies";

  /** The result of {@link #currencySign(Currency, Locale)} for a currency without a single sign. */
  static final int NO_CURRENCY_SIGN = -1;

  private static final Set<String> ISO_CODES = isoCodes();

  /**
   * The ISO 4217 codes reserved for testing ({@code XTS}) and for transactions without a
   * currency ({@code XXX}). Written in text they name no amount, so they never open or
   * close a mention.
   */
  private static final Set<String> NO_CURRENCY_CODES = Set.of("XTS", "XXX");

  /**
   * The symbol table flattened into parallel arrays: the code point at an index denotes
   * the currency code at the same index. The scan looks a symbol up at every text
   * position, and the primitive form keeps that lookup free of boxing.
   */
  private final int[] symbolCodePoints;
  private final String[] currencyCodes;

  /** Whether the symbol table knows {@code $}, which the region prefixes build on. */
  private final boolean dollarPrefixes;

  /** The number scanner for the configured notation. */
  private final NumberScan scan;

  /**
   * Initializes the extractor with the default symbol table and
   * {@link NumberNotation#LATIN_US}.
   */
  public CursorMoneyExtractor() {
    this(DEFAULT_SYMBOLS, NumberNotation.LATIN_US);
  }

  /**
   * Initializes the extractor with the default symbol table and a number notation.
   *
   * @param notation The written convention amounts group digits and mark fractions in.
   *                 Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code notation} is {@code null}.
   */
  public CursorMoneyExtractor(NumberNotation notation) {
    this(DEFAULT_SYMBOLS, notation);
  }

  /**
   * Initializes the extractor with a custom symbol table and
   * {@link NumberNotation#LATIN_US}.
   *
   * @param symbolCurrencies Maps a currency symbol code point to the ISO 4217 code it
   *                         denotes. Must not be {@code null} or empty, no key may be
   *                         {@code null}, every key must be a Unicode currency-symbol
   *                         code point, and every value must be a known ISO 4217 code.
   * @throws IllegalArgumentException Thrown if the map is {@code null} or empty, maps a
   *         {@code null} or non-currency-symbol code point, names an unknown code, or
   *         maps a fullwidth symbol and its narrow form to different currencies.
   */
  public CursorMoneyExtractor(Map<Integer, String> symbolCurrencies) {
    this(symbolCurrencies, NumberNotation.LATIN_US);
  }

  /**
   * Initializes the extractor with a custom symbol table and a number notation.
   *
   * @param symbolCurrencies Maps a currency symbol code point to the ISO 4217 code it
   *                         denotes. Must not be {@code null} or empty, no key may be
   *                         {@code null}, every key must be a Unicode currency-symbol
   *                         code point, and every value must be a known ISO 4217 code.
   * @param notation The written convention amounts group digits and mark fractions in.
   *                 Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if the map is {@code null} or empty, maps a
   *         {@code null} or non-currency-symbol code point, names an unknown currency
   *         code, maps a fullwidth symbol and its narrow form to different currencies,
   *         or {@code notation} is {@code null}.
   */
  public CursorMoneyExtractor(Map<Integer, String> symbolCurrencies, NumberNotation notation) {
    ParamChecks.requireNonNullArg(symbolCurrencies, SYMBOL_CURRENCIES);
    ParamChecks.requireNonEmpty(symbolCurrencies.keySet(), SYMBOL_CURRENCIES);
    ParamChecks.requireNonNullArg(notation, "notation");
    this.scan = new NumberScan(notation);
    final TreeMap<Integer, String> symbols = new TreeMap<>();
    for (final Map.Entry<Integer, String> symbol : symbolCurrencies.entrySet()) {
      if (symbol.getKey() == null) {
        throw new IllegalArgumentException("symbolCurrencies must not map a null code point");
      }
      if (!Character.isValidCodePoint(symbol.getKey())) {
        throw new IllegalArgumentException("not a valid Unicode code point: " + symbol.getKey());
      }
      if (Character.getType(symbol.getKey()) != Character.CURRENCY_SYMBOL) {
        throw new IllegalArgumentException("not a currency symbol code point: "
            + symbol.getKey());
      }
      final String code = symbol.getValue();
      if (code == null || !ISO_CODES.contains(code)) {
        throw new IllegalArgumentException("not an ISO 4217 currency code: " + code);
      }
      final int narrow = Character.codePointAt(
          scan.foldWidths(Character.toString(symbol.getKey())), 0);
      final String previous = symbols.put(narrow, code);
      if (previous != null && !previous.equals(code)) {
        throw new IllegalArgumentException("symbolCurrencies maps the fullwidth and narrow "
            + "forms of code point " + narrow + " to different currencies");
      }
    }
    this.symbolCodePoints = new int[symbols.size()];
    this.currencyCodes = new String[symbols.size()];
    int i = 0;
    for (final Map.Entry<Integer, String> symbol : symbols.entrySet()) {
      symbolCodePoints[i] = symbol.getKey();
      currencyCodes[i] = symbol.getValue();
      i++;
    }
    this.dollarPrefixes = currencyFor('$') != null;
  }

  /**
   * Creates an extractor for a region: its symbol table resolves ambiguous symbols the
   * way the region does, so in an Australian document {@code $} denotes {@code AUD}, and
   * it reads numbers in the notation the region writes them in, so a German document's
   * {@code 1.234,56} is a little over a thousand.
   *
   * <p>Both decisions are derived from JDK locale data rather than from a hard-coded list
   * of countries. The symbol override applies when the region's own currency is written
   * with a single currency-sign code point in that region; that symbol then maps to the
   * region's currency and all other defaults stay. Regions whose conventional symbol is
   * not a single currency sign, for example a letter, keep the default table unchanged.
   * The notation comes from {@link NumberNotation#forLocale(Locale)}. This is the hook for
   * document-level location evidence: once a pipeline knows where a document speaks from,
   * money in it is identified in the right currency and can be converted through
   * {@link FxRates}.</p>
   *
   * @param region A locale with a country component. Must not be {@code null} and must
   *               name a region with a currency.
   * @return A {@link CursorMoneyExtractor} for the region. Never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code region} is {@code null} or has no
   *         currency.
   */
  public static CursorMoneyExtractor forRegion(Locale region) {
    ParamChecks.requireNonNullArg(region, "region");
    Currency currency = null;
    IllegalArgumentException unknownRegion = null;
    try {
      currency = Currency.getInstance(region);
    } catch (IllegalArgumentException e) {
      unknownRegion = e;
    }
    if (currency == null) {
      throw new IllegalArgumentException("region has no currency: " + region, unknownRegion);
    }
    final NumberNotation regionNotation = NumberNotation.forLocale(region);
    final int sign = currencySign(currency, region);
    if (sign == NO_CURRENCY_SIGN) {
      return new CursorMoneyExtractor(regionNotation);
    }
    final Map<Integer, String> symbols = new HashMap<>(DEFAULT_SYMBOLS);
    symbols.put(sign, currency.getCurrencyCode());
    return new CursorMoneyExtractor(symbols, regionNotation);
  }

  /**
   * Reads the single currency-sign code point a locale writes a currency with, which is
   * what makes a symbol table entry possible.
   *
   * @param currency The currency. Must not be {@code null}.
   * @param locale The locale whose spelling of the symbol is read. Must not be
   *               {@code null}.
   * @return The code point of the symbol with fullwidth forms folded, as the scan reads
   *         it, or {@link #NO_CURRENCY_SIGN} if the locale spells the currency with more
   *         than one code point or with a code point that is not a currency sign, such as
   *         {@code CHF}.
   */
  static int currencySign(Currency currency, Locale locale) {
    final String symbol = new NumberScan(NumberNotation.forLocale(locale))
        .foldWidths(currency.getSymbol(locale)).toString();
    if (symbol.codePointCount(0, symbol.length()) != 1) {
      return NO_CURRENCY_SIGN;
    }
    final int cp = symbol.codePointAt(0);
    return Character.getType(cp) == Character.CURRENCY_SYMBOL ? cp : NO_CURRENCY_SIGN;
  }

  /**
   * {@inheritDoc}
   *
   * <p>The scan resumes behind each reported mention, so mentions never overlap.</p>
   */
  @Override
  public List<MoneyAmount> extract(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    return scan(scan.foldWidths(text));
  }

  /**
   * Scans width-folded text, whose offsets are those of the original text.
   *
   * @param text The text with fullwidth forms folded. Must not be {@code null}.
   * @return The mentions in text order, non-overlapping. Never {@code null}.
   */
  private List<MoneyAmount> scan(CharSequence text) {
    final List<MoneyAmount> mentions = new ArrayList<>();
    int i = 0;
    while (i < text.length()) {
      final MoneyAmount mention = matchAt(text, i);
      if (mention != null) {
        mentions.add(mention);
        i = mention.span().getEnd();
      } else {
        i += Character.charCount(Character.codePointAt(text, i));
      }
    }
    return Collections.unmodifiableList(mentions);
  }

  /**
   * Tries the three mention shapes at one position: symbol first, ISO code first,
   * number first. A leading minus, {@code -} or U+2212, counts only at a left boundary,
   * on every path alike, so {@code -USD 5} is negative while the hyphen in a range
   * such as {@code $100-$200} or {@code USD 10-USD 20} never negates the second
   * amount. A digit that
   * continues a comma-grouped number the scanner rejected never starts a number-first
   * mention, so the tail {@code 000} of {@code 1,00,000 USD} is not read as 0 USD.
   * A dollar-prefixed region symbol such as {@code HK$} is tried before the bare
   * symbol. A known symbol directly preceded by any other Latin letter never starts a
   * symbol-first mention, since it is the tail of a longer symbol the table does not
   * know, so {@code FOO$50} is not read as 50 USD.
   *
   * @param text The text being scanned.
   * @param start The offset the candidate mention would start at.
   * @return The mention starting at {@code start}, or {@code null} when none matches.
   */
  private MoneyAmount matchAt(CharSequence text, int start) {
    int i = start;
    boolean negative = false;
    if (scan.minusAt(text, i)) {
      negative = true;
      i++;
    }
    final int cp = scan.codePointAt(text, i);
    if (dollarPrefixes && isUpperAscii(cp)
        && (negative ? scan.signBoundaryBefore(text, start) : scan.boundaryBefore(text, i))) {
      final int prefixEnd = dollarPrefixEnd(text, i);
      if (prefixEnd > 0) {
        return symbolFirst(text, start, prefixEnd,
            DOLLAR_PREFIXES.get(text.subSequence(i, prefixEnd).toString()), negative);
      }
    }
    final String symbolCurrency = currencyFor(cp);
    if (symbolCurrency != null
        && !latinLetterBefore(text, i)
        && (!negative || scan.signBoundaryBefore(text, start))) {
      return symbolFirst(text, start, i, symbolCurrency, negative);
    }
    if (isUpperAscii(cp) && scan.boundaryBefore(text, i)
        && (!negative || scan.signBoundaryBefore(text, start))) {
      final MoneyAmount isoFirst = isoFirst(text, start, i, negative);
      if (isoFirst != null) {
        return isoFirst;
      }
    }
    if (Character.isDigit(cp)
        && !scan.continuesNumber(text, i)
        && (negative ? scan.signBoundaryBefore(text, start)
            : scan.boundaryBefore(text, i))) {
      return numberFirst(text, start, i, negative);
    }
    return null;
  }

  /**
   * Finds a dollar-prefixed region symbol, such as {@code HK$}, at a position.
   *
   * @param text The text being scanned.
   * @param start The offset of the first prefix letter.
   * @return The offset of the {@code $} behind a known prefix, or {@code -1} when no
   *         known prefix and {@code $} start at {@code start}.
   */
  private int dollarPrefixEnd(CharSequence text, int start) {
    int end = start;
    while (end - start < MAX_DOLLAR_PREFIX_LENGTH && isUpperAscii(scan.charAt(text, end))) {
      end++;
    }
    return scan.charAt(text, end) == '$'
        && DOLLAR_PREFIXES.containsKey(text.subSequence(start, end).toString()) ? end : -1;
  }

  /**
   * Matches {@code $1,234.56}, {@code -$5}, {@code $1.2M}, and {@code $ 100}.
   *
   * @param text The text being scanned.
   * @param start The offset the mention starts at, the minus sign included.
   * @param symbolIndex The offset of the currency symbol.
   * @param currency The ISO 4217 code the symbol denotes.
   * @param negative {@code true} if a minus sign opens the mention.
   * @return The mention, or {@code null} when no number follows the symbol.
   */
  private MoneyAmount symbolFirst(CharSequence text, int start, int symbolIndex,
      String currency, boolean negative) {
    int i = symbolIndex + Character.charCount(scan.codePointAt(text, symbolIndex));
    if (scan.whitespaceAt(text, i)) {
      i++;
    }
    return mention(text, start, scan.parse(text, i, true), currency, negative);
  }

  /**
   * Matches {@code USD 100}, {@code -USD 5}, and {@code USD 1.2 million}.
   *
   * @param text The text being scanned.
   * @param start The offset the mention starts at, the minus sign included.
   * @param codeIndex The offset of the ISO 4217 code.
   * @param negative {@code true} if a minus sign opens the mention.
   * @return The mention, or {@code null} when no known code and number follow.
   */
  private MoneyAmount isoFirst(CharSequence text, int start, int codeIndex,
      boolean negative) {
    final String code = isoCodeAt(text, codeIndex);
    if (code == null || !scan.whitespaceAt(text, codeIndex + 3)) {
      return null;
    }
    return mention(text, start, scan.parse(text, codeIndex + 4, true),
        code, negative);
  }

  /**
   * Matches {@code 100 USD}, {@code 50\u20AC} (euro sign), {@code 3.5m USD}, and
   * {@code 1.2 million dollars}.
   *
   * @param text The text being scanned.
   * @param start The offset the mention starts at, the minus sign included.
   * @param digitIndex The offset of the first digit.
   * @param negative {@code true} if a minus sign opens the mention.
   * @return The mention, or {@code null} when no currency marker follows the number.
   */
  private MoneyAmount numberFirst(CharSequence text, int start, int digitIndex,
      boolean negative) {
    final NumberScan.Result number = scan.parse(text, digitIndex, true);
    if (number == null) {
      return null;
    }
    final int cp = scan.codePointAt(text, number.end());
    final String currency = currencyFor(cp);
    if (currency != null) {
      final NumberScan.Result extended = new NumberScan.Result(number.value(),
          number.end() + Character.charCount(cp));
      return mention(text, start, extended, currency, negative);
    }
    if (cp != NumberScan.NO_CODE_POINT && scan.whitespaceAt(text, number.end())) {
      final int symbol = scan.codePointAt(text, number.end() + 1);
      final String symbolCurrency = currencyFor(symbol);
      if (symbolCurrency != null) {
        return mention(text, start, new NumberScan.Result(number.value(),
            number.end() + 1 + Character.charCount(symbol)), symbolCurrency, negative);
      }
      final String code = isoCodeAt(text, number.end() + 1);
      if (code != null) {
        return mention(text, start,
            new NumberScan.Result(number.value(), number.end() + 4), code, negative);
      }
      final CurrencyWord word = currencyWordAt(text, digitIndex, number, number.end() + 1);
      if (word != null) {
        return mention(text, start,
            new NumberScan.Result(number.value(), word.end()), word.currency(), negative);
      }
    }
    return null;
  }

  /**
   * Reads a spelled-out currency word at a position, as in the {@code dollars} of
   * {@code 1.2 million dollars}. The scale word, if any, was consumed with the number,
   * so the currency word is the token directly behind it.
   *
   * <p>A hyphen directly behind the word makes it the first element of a compound such as
   * {@code euro-cent} or {@code dollar-denominated}, which names no amount, so the
   * candidate is rejected there as it is when the word runs into further letters or
   * digits.</p>
   *
   * <p>{@code pound} and {@code pounds} followed by {@code sterling} take that word into
   * the mention. Otherwise, an unscaled number of pounds in a weight context, as
   * {@link PoundWeight} reads it, names no currency, so {@code 3 pounds of flour} is no
   * amount while {@code 3 billion pounds} is.</p>
   *
   * @param text The text being scanned.
   * @param digitIndex The offset of the first digit of the amount.
   * @param number The scanned amount, scale word included.
   * @param start The offset of the first letter of the candidate word.
   * @return The word, or {@code null} when the letters at {@code start} name no currency,
   *         are part of a longer token, or weigh rather than pay.
   */
  private CurrencyWord currencyWordAt(CharSequence text, int digitIndex,
      NumberScan.Result number, int start) {
    final int end = scan.wordEnd(text, start, MAX_CURRENCY_WORD_LENGTH);
    if (end < 0 || scan.charAt(text, end) == '-') {
      return null;
    }
    final String word = StringUtil.toLowerCase(text.subSequence(start, end));
    final String currency = CURRENCY_WORDS.get(word);
    if (currency == null) {
      return null;
    }
    if (POUND.equals(word) || POUNDS.equals(word)) {
      final int sterlingEnd = sterlingEnd(text, end);
      if (sterlingEnd > 0) {
        return new CurrencyWord(currency, sterlingEnd);
      }
      final NumberScan.Result unscaled = scan.parse(text, digitIndex, false);
      if (unscaled != null && unscaled.end() == number.end()
          && new PoundWeight(scan, text).isWeight(digitIndex, end)) {
        return null;
      }
    }
    return new CurrencyWord(currency, end);
  }

  /**
   * Reads {@code sterling} after one whitespace character, as in {@code 3 pounds sterling}.
   *
   * @param text The text being scanned.
   * @param index The offset behind {@code pound} or {@code pounds}.
   * @return The exclusive end offset of {@code sterling}, or {@code -1} when the word does
   *         not follow.
   */
  private int sterlingEnd(CharSequence text, int index) {
    if (index >= text.length() || !scan.whitespaceAt(text, index)) {
      return -1;
    }
    final int end = scan.wordEnd(text, index + 1, MAX_CURRENCY_WORD_LENGTH);
    return end > 0 && STERLING.equals(StringUtil.toLowerCase(text.subSequence(index + 1, end)))
        ? end : -1;
  }

  /**
   * Builds a mention from a scanned number, rejecting it when the number is missing or
   * does not end at a boundary.
   *
   * @param text The text being scanned.
   * @param start The offset the mention starts at.
   * @param number The scanned number, or {@code null} when the scan failed.
   * @param currency The ISO 4217 code of the mention.
   * @param negative {@code true} if a minus sign opens the mention.
   * @return The mention, or {@code null} when it is not a complete match.
   */
  private MoneyAmount mention(CharSequence text, int start, NumberScan.Result number,
      String currency, boolean negative) {
    if (number == null || !scan.boundaryAfter(text, number.end())) {
      return null;
    }
    final BigDecimal amount = negative ? number.value().negate() : number.value();
    return new MoneyAmount(new Span(start, number.end()), amount, currency);
  }

  /**
   * Reads a known ISO 4217 code at a position.
   *
   * @param text The text being scanned.
   * @param start The offset of the first letter of the candidate code.
   * @return The code, or {@code null} when the three letters at {@code start} are no
   *         known code or are part of a longer run.
   */
  private String isoCodeAt(CharSequence text, int start) {
    if (start + 3 > text.length() || !scan.boundaryBefore(text, start)) {
      return null;
    }
    for (int i = start; i < start + 3; i++) {
      if (!isUpperAscii(text.charAt(i))) {
        return null;
      }
    }
    if (!scan.boundaryAfter(text, start + 3)) {
      return null;
    }
    final String code = text.subSequence(start, start + 3).toString();
    return ISO_CODES.contains(code) && !NO_CURRENCY_CODES.contains(code) ? code : null;
  }

  /**
   * Resolves the currency a symbol code point denotes.
   *
   * @param cp The code point to look up; {@link NumberScan#NO_CODE_POINT} matches no
   *           symbol.
   * @return The ISO 4217 code the symbol denotes, or {@code null} when {@code cp} is no
   *         known currency symbol.
   */
  private String currencyFor(int cp) {
    final int index = Arrays.binarySearch(symbolCodePoints, cp);
    return index < 0 ? null : currencyCodes[index];
  }

  /**
   * Classifies a letter of an ISO 4217 code or a dollar prefix.
   *
   * @param cp The code point to classify.
   * @return {@code true} if {@code cp} is an ASCII capital letter.
   */
  private boolean isUpperAscii(int cp) {
    // ISO 4217 alphabetic codes, and the region prefixes built on them, are uppercase ASCII.
    return cp >= 'A' && cp <= 'Z';
  }

  /**
   * Checks whether the preceding base character is a Latin letter, skipping its marks. A
   * known currency symbol in that context is the tail of a multi-character symbol the
   * table does not know, such as {@code FOO$}, and must not match as the bare symbol.
   * Letters of other scripts do not count, since Chinese or Russian prose writes a price
   * directly behind a word.
   *
   * @param text The text being scanned. Must not be {@code null}.
   * @param index The offset of the candidate symbol.
   * @return {@code true} if a Latin letter, with optional combining marks, precedes the
   *         symbol.
   */
  private boolean latinLetterBefore(CharSequence text, int index) {
    final int cp = scan.baseCodePointBefore(text, index);
    return cp != NumberScan.NO_CODE_POINT && Character.isLetter(cp)
        && Character.UnicodeScript.of(cp) == Character.UnicodeScript.LATIN;
  }

  /**
   * An intermediate parse result: the currency a spelled-out word names and the exclusive
   * end offset behind it.
   */
  private record CurrencyWord(String currency, int end) {
  }

  /**
   * @return The alphabetic codes of every currency the JDK knows. Never {@code null}.
   */
  private static Set<String> isoCodes() {
    final Set<String> codes = new HashSet<>();
    for (final Currency currency : Currency.getAvailableCurrencies()) {
      codes.add(currency.getCurrencyCode());
    }
    return Collections.unmodifiableSet(codes);
  }
}
