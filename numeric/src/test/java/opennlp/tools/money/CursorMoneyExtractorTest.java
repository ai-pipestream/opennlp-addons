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
import java.text.NumberFormat;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.extraction.NumberNotation;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the recognized money shapes, the normalization of grouping and scale markers,
 * and the reject cases that keep bare numbers and near-misses out of the money layer.
 */
public class CursorMoneyExtractorTest {

  private final CursorMoneyExtractor extractor = new CursorMoneyExtractor();

  private MoneyAmount single(String text) {
    final List<MoneyAmount> mentions = extractor.extract(text);
    assertEquals(1, mentions.size(), "expected one mention in: " + text);
    return mentions.get(0);
  }

  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "$1,234.56; 1234.56; USD",
      "$1,234,567.89; 1234567.89; USD",
      "$ 100; 100; USD",
      "\u20AC50; 50; EUR",      // U+20AC, the euro sign
      "50\u20AC; 50; EUR",
      "\u00A32.5k; 2500.0; GBP",   // U+00A3, the pound sign
      "\u00A51000; 1000; JPY",     // U+00A5, the yen sign
      "USD 100; 100; USD",
      "100 USD; 100; USD",
      "$1.2M; 1200000.0; USD",
      "$3bn; 3000000000; USD",
      "$3 billion; 3000000000; USD",
      "USD 1.2 million; 1200000.0; USD",
      "1.2 million USD; 1200000.0; USD",
      "-$5; -5; USD",
      "-5 USD; -5; USD",
      "$0.00; 0.00; USD",
      "CHF 42; 42; CHF",
      "\u0661\u0662\u0663 USD; 123; USD",                     // Arabic-Indic digits
      "$\u0661,\u0662\u0663\u0664.\u0665\u0660; 1234.50; USD",  // grouped and fractional
      "\uFF15\uFF10 dollars; 50; USD",                        // fullwidth digits
      "\u0967\u0968.\u0969 EUR; 12.3; EUR"                    // Devanagari digits
  })
  void testRecognizedShapesCoverTheFullMention(String text, String amount, String currency) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(0, text.length()), mention.span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
    assertEquals(currency, mention.currency(), text);
  }

  @Test
  void testMentionInsideSentenceHasExactSpan() {
    final MoneyAmount mention = single("they paid $1.2M for it.");
    assertEquals(new Span(10, 15), mention.span());
    assertEquals(0, new BigDecimal("1200000").compareTo(mention.amount()));
  }

  /**
   * Verifies the dollar-prefixed region symbols: {@code HK$50} is Hong Kong dollars and
   * {@code US$50} is US dollars, whatever plain {@code $} denotes in the table. The
   * mention covers the prefix, a leading minus, and any scale marker.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "HK$50; 50; HKD",
      "US$50; 50; USD",
      "NZ$50; 50; NZD",
      "R$50; 50; BRL",
      "A$50; 50; AUD",
      "AU$1,200.50; 1200.50; AUD",
      "CA$75; 75; CAD",
      "C$75; 75; CAD",
      "S$20; 20; SGD",
      "SG$20; 20; SGD",
      "NT$300; 300; TWD",
      "TW$300; 300; TWD",
      "MX$90; 90; MXN",
      "Z$10; 10; ZWL",
      "-HK$50; -50; HKD",
      "US$ 1.5M; 1500000.0; USD"
  })
  void testDollarPrefixedRegionSymbols(String text, String amount, String currency) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(0, text.length()), mention.span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
    assertEquals(currency, mention.currency(), text);
  }

  /**
   * Verifies that a region prefix names its own currency even where plain {@code $}
   * denotes another, and that several prefixed amounts in one sentence each resolve.
   */
  @Test
  void testDollarPrefixIsIndependentOfThePlainSymbol() {
    final CursorMoneyExtractor australian = CursorMoneyExtractor.forRegion(Locale.of("en", "AU"));
    assertEquals("AUD", australian.extract("$5").get(0).currency());
    assertEquals("USD", australian.extract("US$5").get(0).currency());
    assertEquals(List.of("HKD", "NZD", "BRL", "USD", "AUD"),
        extractor.extract("HK$50 NZ$50 R$50 US$50 A$50").stream()
            .map(MoneyAmount::currency).toList());
  }

  /**
   * Verifies that a known symbol directly preceded by a Latin letter that forms no known
   * region prefix is read as part of a longer symbol the table does not know and yields
   * no mention, so {@code FOO$50} and {@code Ü$5} never report a wrong amount in
   * the currency of plain {@code $}. A prefix glued to a preceding word is no prefix.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "FOO$50",              // unknown three-letter prefix
      "X$50",                // unknown one-letter prefix
      "wordA$50",            // prefix glued to a word
      "\u00DC$5",           // Latin letter with diaeresis
      "gi\u00E1$50",        // Vietnamese word
      "\u0110\u1EA1$50"    // Vietnamese letters from Latin Extended Additional
  })
  void testSymbolAfterLetterIsALongerSymbolAndYieldsNoMention(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /**
   * Verifies that a symbol directly after prose in a script without Latin letters still
   * matches, since Chinese and Russian write prices without a space.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "\u4EF7\u683C\u00A5100; 100; JPY",
      "\u552E\u4EF7\u20AC50; 50; EUR",
      "\u0426\u0435\u043D\u0430\u20AC50; 50; EUR",
      "\u4EF7\u683C$100; 100; USD"
  })
  void testSymbolAfterNonLatinProseMatches(String text, String amount, String currency) {
    final MoneyAmount mention = single(text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
    assertEquals(currency, mention.currency(), text);
  }

  /**
   * Verifies that region prefixes need {@code $} in the symbol table: a table that knows
   * only the euro sign reads no dollars at all.
   */
  @Test
  void testDollarPrefixNeedsTheDollarSign() {
    final CursorMoneyExtractor euroOnly = new CursorMoneyExtractor(Map.of(0x20AC, "EUR"));
    assertTrue(euroOnly.extract("HK$50").isEmpty());
  }

  /**
   * Verifies that the bare symbol keeps matching at ordinary left contexts while the
   * letter guard is in place: at the text start and after a space.
   */
  @Test
  void testBareSymbolStillMatchesAtOrdinaryBoundaries() {
    assertEquals("USD", single("$50").currency());
    assertEquals(new Span(4, 7), single("pay $50").span());
  }

  @Test
  void testMultipleMentions() {
    final List<MoneyAmount> mentions = extractor.extract("paid $5 and \u20AC3 today");
    assertEquals(2, mentions.size());
    assertEquals("USD", mentions.get(0).currency());
    assertEquals("EUR", mentions.get(1).currency());
  }

  /**
   * Verifies that the hyphen in a price range is not read as a minus sign: both
   * amounts of {@code $100-$200} are positive and their spans exclude the hyphen.
   */
  @Test
  void testHyphenatedRangeYieldsTwoPositiveMentions() {
    final List<MoneyAmount> mentions = extractor.extract("$100-$200");
    assertEquals(2, mentions.size());
    assertEquals(new Span(0, 4), mentions.get(0).span());
    assertEquals(0, new BigDecimal("100").compareTo(mentions.get(0).amount()));
    assertEquals(new Span(5, 9), mentions.get(1).span());
    assertEquals(0, new BigDecimal("200").compareTo(mentions.get(1).amount()));
  }

  /**
   * Verifies that the hyphen in a range of symbol-suffix mentions is not read as a
   * minus sign: both amounts of {@code 50\u20AC-60\u20AC} (euro signs) are positive,
   * although the code point before the hyphen is a currency symbol rather than a
   * digit.
   */
  @Test
  void testHyphenatedSymbolSuffixRangeYieldsTwoPositiveMentions() {
    final List<MoneyAmount> mentions = extractor.extract("50\u20AC-60\u20AC");
    assertEquals(2, mentions.size());
    assertEquals(new Span(0, 3), mentions.get(0).span());
    assertEquals(0, new BigDecimal("50").compareTo(mentions.get(0).amount()));
    assertEquals("EUR", mentions.get(0).currency());
    assertEquals(new Span(4, 7), mentions.get(1).span());
    assertEquals(0, new BigDecimal("60").compareTo(mentions.get(1).amount()));
    assertEquals("EUR", mentions.get(1).currency());
  }

  /**
   * Verifies that a hyphen after a symbol-suffix mention never negates a following
   * symbol-first mention either: {@code 50\u20AC-$60} (euro sign) reports two positive
   * amounts in their own currencies.
   */
  @Test
  void testHyphenBetweenSuffixAndPrefixMentionsIsNotAMinus() {
    final List<MoneyAmount> mentions = extractor.extract("50\u20AC-$60");
    assertEquals(2, mentions.size());
    assertEquals(0, new BigDecimal("50").compareTo(mentions.get(0).amount()));
    assertEquals("EUR", mentions.get(0).currency());
    assertEquals(new Span(4, 7), mentions.get(1).span());
    assertEquals(0, new BigDecimal("60").compareTo(mentions.get(1).amount()));
    assertEquals("USD", mentions.get(1).currency());
  }

  /**
   * Verifies that a hyphen directly after a letter is ordinary prose punctuation, not
   * a minus sign, so {@code pre-$5 deal} reports a positive amount.
   */
  @Test
  void testHyphenAfterLetterIsNotAMinus() {
    final MoneyAmount mention = single("pre-$5 deal");
    assertEquals(new Span(4, 6), mention.span());
    assertEquals(0, new BigDecimal("5").compareTo(mention.amount()));
  }

  /**
   * Verifies that a genuinely negative symbol-first mention keeps its sign at every
   * boundary the number-first shape accepts: the text start, after whitespace, and
   * after non-alphanumeric punctuation.
   */
  @Test
  void testNegativeSymbolFirstAtBoundariesKeepsTheSign() {
    final MoneyAmount atStart = single("-$5");
    assertEquals(new Span(0, 3), atStart.span());
    assertEquals(0, new BigDecimal("-5").compareTo(atStart.amount()));

    final MoneyAmount afterSpace = single("balance -$5");
    assertEquals(new Span(8, 11), afterSpace.span());
    assertEquals(0, new BigDecimal("-5").compareTo(afterSpace.amount()));

    final MoneyAmount afterParenthesis = single("(-$5)");
    assertEquals(new Span(1, 4), afterParenthesis.span());
    assertEquals(0, new BigDecimal("-5").compareTo(afterParenthesis.amount()));
  }

  /**
   * Verifies that a minus sign before an ISO code negates the amount and opens the span,
   * as it does before a symbol: {@code -USD 5} is minus five dollars, not plus five.
   */
  @Test
  void testNegativeCodeFirstKeepsTheSign() {
    final MoneyAmount atStart = single("-USD 5");
    assertEquals(new Span(0, 6), atStart.span());
    assertEquals(0, new BigDecimal("-5").compareTo(atStart.amount()));
    assertEquals("USD", atStart.currency());

    final MoneyAmount scaled = single("balance -EUR 1.2 million today");
    assertEquals(new Span(8, 24), scaled.span());
    assertEquals(0, new BigDecimal("-1200000").compareTo(scaled.amount()));
    assertEquals("EUR", scaled.currency());
  }

  /**
   * Verifies the currency signs of the default table that name one currency only,
   * before and after the amount.
   *
   * @param sign The currency sign.
   * @param currency The ISO 4217 code it denotes.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "\u20B4; UAH", "\u20A6; NGN", "\u20B1; PHP", "\u20B8; KZT", "\u20BC; AZN",
      "\u20BE; GEL", "\u20AD; LAK", "\u20AE; MNT", "\u20A1; CRC", "\u20B2; PYG",
      "\u20B5; GHS", "\u058F; AMD", "\u09F3; BDT", "\u17DB; KHR", "\u060B; AFN"
  })
  void testSingleCurrencySigns(String sign, String currency) {
    for (final String text : List.of(sign + "1,500", "1,500" + sign)) {
      final MoneyAmount mention = single(text);
      assertEquals(new Span(0, text.length()), mention.span(), text);
      assertEquals(0, new BigDecimal("1500").compareTo(mention.amount()), text);
      assertEquals(currency, mention.currency(), text);
    }
  }

  /**
   * Verifies that signs shared by several currencies and signs without an ISO 4217 code
   * name no amount: the rupee sign U+20A8, the rial sign U+FDFC, and the bitcoin sign.
   *
   * @param sign The currency sign the default table does not know.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u20A8", "\uFDFC", "\u20BF"})
  void testAmbiguousOrCodelessSignsYieldNoMention(String sign) {
    assertTrue(extractor.extract(sign + "100").isEmpty(), sign);
    assertTrue(extractor.extract("100" + sign).isEmpty(), sign);
  }

  /**
   * Verifies that an amount grouped with word spaces, as French and other text typed on
   * a keyboard often writes it, yields no mention instead of a partial value: neither the
   * leading group nor the trailing {@code 000} is an amount of its own.
   */
  @ParameterizedTest
  @ValueSource(strings = {"1 000 USD", "$1 234", "\u20AC1 500 000", "USD 2 500",
      "3 000 dollars", "1,000 000 USD"})
  void testAmountGroupedWithWordSpacesYieldsNoMention(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /**
   * Verifies that the narrow and figure spaces group an amount like the no-break space,
   * and that a year before an amount is no leading group.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "$1\u2007234; 1234; 0; 6",
      "$1\u200A234\u200A567; 1234567; 0; 10",
      "1\u2009500\u2009000 EUR; 1500000; 0; 13",
      "In 2026 100 USD were paid; 100; 8; 15"
  })
  void testSpaceGroupedAmounts(String text, String amount, int start, int end) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(start, end), mention.span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
  }

  /**
   * Verifies that the Unicode minus sign U+2212, which Swedish and other locales write
   * before a negative number, negates an amount and signs an exponent like the ASCII
   * hyphen-minus, and that the mention covers it.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "\u2212$5; -5; USD",
      "\u2212USD 5; -5; USD",
      "\u22125 EUR; -5; EUR",
      "\u22121.5 million dollars; -1500000; USD",
      "$1e\u22123; 0.001; USD"
  })
  void testUnicodeMinusSign(String text, String amount, String currency) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(0, text.length()), mention.span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
    assertEquals(currency, mention.currency(), text);
  }

  /**
   * Verifies that a hyphen before an ISO code is a minus sign only at a sign boundary:
   * in the range {@code USD 10-USD 20} and the compound {@code pre-USD 5} it is prose
   * punctuation, and both amounts stay positive.
   */
  @Test
  void testHyphenBeforeCodeAfterDigitOrLetterIsNotAMinus() {
    final List<MoneyAmount> range = extractor.extract("USD 10-USD 20");
    assertEquals(2, range.size());
    assertEquals(new Span(0, 6), range.get(0).span());
    assertEquals(0, new BigDecimal("10").compareTo(range.get(0).amount()));
    assertEquals(new Span(7, 13), range.get(1).span());
    assertEquals(0, new BigDecimal("20").compareTo(range.get(1).amount()));

    final MoneyAmount compound = single("pre-USD 5 deal");
    assertEquals(new Span(4, 9), compound.span());
    assertEquals(0, new BigDecimal("5").compareTo(compound.amount()));
  }

  /**
   * Verifies that an amount grouped in a convention the scanner cannot parse is
   * rejected entirely rather than truncated to a wildly wrong value: the
   * malformed {@code \u20B91,00,00} (rupee sign) must not report 1 INR, and
   * {@code 1,00,00 USD} must not report 0 USD off a restarted scan over the tail
   * {@code 00}.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "\u20B91,00,00",        // symbol first, groups of two without a group of three
      "1,00,00 USD",          // number first, the same
      "USD 1,00,00",          // code first, the same
      "$1,23",                // short trailing group
      "\u20AC1.234,56"        // European decimal comma after a dot-read decimal
  })
  void testGroupingTheScannerCannotParseYieldsNoMention(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /**
   * Verifies that a comma not followed by a digit is ordinary punctuation behind the
   * amount: {@code $5, sure} keeps its mention and the span ends before the comma.
   */
  @Test
  void testTrailingCommaWithoutDigitStillEndsTheMatch() {
    final MoneyAmount mention = single("$5, sure");
    assertEquals(new Span(0, 2), mention.span());
    assertEquals(0, new BigDecimal("5").compareTo(mention.amount()));
  }

  /**
   * Verifies the exact spans of a mention at the very start and at the very end of the
   * text, where the boundary checks run against the text bounds.
   */
  @Test
  void testMentionAtTextStartAndEnd() {
    assertEquals(new Span(0, 2), single("$5 up front").span());
    assertEquals(new Span(11, 13), single("the fee is $7").span());
  }

  @Test
  void testTrailingPunctuationIsNotIncluded() {
    final MoneyAmount mention = single("it cost $3.20.");
    assertEquals("$3.20", mention.span().getCoveredText("it cost $3.20.").toString());
  }

  @ParameterizedTest
  @ValueSource(strings = {
      "5%",                  // percent is not money
      "the 100 things",      // bare number
      "USD alone",           // code without a number
      "$x",                  // symbol without a number
      "$5x",                 // invalid letter suffix invalidates the match
      "100 USDX",            // not an ISO code
      "chapter USD",         // no number after the code
      "USD -5",              // the code-first shape takes no leading minus
      "call 555,1234 now"    // invalid grouping, no currency
  })
  void testRejectedShapes(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /**
   * Verifies the spelled-out currency words: the word follows the amount and any scale
   * marker, and the mention covers the whole phrase including the word.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "50 dollars; 50; USD",
      "1 dollar; 1; USD",
      "1.2 million dollars; 1200000.0; USD",
      "50 euros; 50; EUR",
      "1 euro; 1; EUR",
      "3 billion pounds; 3000000000; GBP",
      "40 million sterling; 40000000; GBP",
      "1,200 yen; 1200; JPY",
      "500 rupees; 500; INR",
      "3.5k dollars; 3500.0; USD",
      "-20 dollars; -20; USD",
      "12 trillion yuan; 12000000000000; CNY",
      "80 renminbi; 80; CNY",
      "300 roubles; 300; RUB",
      "25 shekels; 25; ILS",
      "900 baht; 900; THB"
  })
  void testSpelledOutCurrencyWordsCoverTheFullMention(String text, String amount,
      String currency) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(0, text.length()), mention.span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
    assertEquals(currency, mention.currency(), text);
  }

  /**
   * Verifies that {@code pound} and {@code pounds} in a weight context name no currency:
   * a following container or ounce, {@code of} and a commodity, {@code in weight},
   * {@code per square inch}, or a weighing or lifting verb before the number. The count
   * of ounces is read in the digits of any script, like the count of pounds.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "3 pounds of flour",
      "bought 5 pounds of apples at the market",
      "1 pound of butter",
      "2 pounds of sugar",
      "a 10 pound bag",
      "30 pounds per square inch",
      "30 pounds per sq in",
      "he weighs 180 pounds",
      "the parcel weighed 12 pounds",
      "lost 15 pounds last month",
      "gained 5 pounds",
      "lifted 200 pounds",
      "3 pounds 8 ounces",
      "3 pounds \u0668 ounces",           // Arabic-Indic eight
      "\u0969 pounds \u096E oz",           // Devanagari three and eight
      "6 pounds in weight"
  })
  void testPoundsOfWeightAreNotSterling(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /**
   * Verifies that sterling amounts in pounds still read as GBP: scaled amounts, prices
   * per unit, payments, losses at a place, and a trailing {@code sterling}, which the
   * mention then covers.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "3 billion pounds; 3000000000; 0; 16",
      "500 thousand pounds of funding; 500000; 0; 19",
      "paid 50 pounds for the ticket; 50; 5; 14",
      "raised 200 pounds of funding; 200; 7; 17",
      "3 pounds sterling; 3; 0; 17",
      "paid 25 pounds sterling yesterday; 25; 5; 23",
      "tickets cost 10 pounds each; 10; 13; 22",
      "he earns 20 pounds per hour; 20; 9; 18",
      "Rice costs 2 pounds per kg.; 2; 11; 19",
      "Apples cost 3 pounds per pound.; 3; 12; 20",
      "Office rent is 40 pounds per square foot.; 40; 15; 24",
      "Butter costs 5 pounds per box.; 5; 13; 21",
      "she paid 50 pounds in cash; 50; 9; 18",
      "he lost 50 pounds at the casino; 50; 8; 17",
      "a fine of 500 pounds of his money; 500; 10; 20",
      "stole 200 pounds of gold; 200; 6; 16"
  })
  void testPoundsOfMoneyAreSterling(String text, String amount, int start, int end) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(start, end), mention.span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mention.amount()), text);
    assertEquals("GBP", mention.currency(), text);
  }

  /**
   * Verifies that the ISO 4217 testing code {@code XTS} and the no-currency code
   * {@code XXX} name no currency, in either position and with a sign or a scale word,
   * while a withdrawn code such as {@code DEM} is still a currency.
   */
  @ParameterizedTest
  @ValueSource(strings = {"XTS 5", "5 XTS", "XXX 5", "5 XXX", "-XTS 10", "XXX 1.2 million"})
  void testTestingAndNoCurrencyCodesYieldNoMention(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
    assertEquals("DEM", single("DEM 5").currency());
  }

  @Test
  void testCurrencyWordIsMatchedCaseInsensitively() {
    assertEquals("USD", single("50 Dollars").currency());
    assertEquals("EUR", single("50 EUROS").currency());
  }

  @Test
  void testCurrencyWordMentionInsideSentenceHasExactSpan() {
    final MoneyAmount mention = single("the fund raised 1.2 million dollars last year");
    assertEquals(new Span(16, 35), mention.span());
    assertEquals(0, new BigDecimal("1200000").compareTo(mention.amount()));
  }

  @Test
  void testCurrencyWordInTheEuropeanNotation() {
    final CursorMoneyExtractor european = new CursorMoneyExtractor(NumberNotation.LATIN_EU);
    final List<MoneyAmount> mentions = european.extract("1.234,56 euros");
    assertEquals(1, mentions.size());
    assertEquals(0, new BigDecimal("1234.56").compareTo(mentions.get(0).amount()));
    assertEquals("EUR", mentions.get(0).currency());
  }

  /**
   * Verifies that the word table stays a table of currencies: an ordinary noun after a
   * number is not money, a currency subunit is not the currency, a word naming several
   * currencies at once is not guessed at, and a word that only begins like a currency
   * word does not match. The everyday English verb {@code won} is excluded for the same
   * reason, although it does name a currency.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "5 apples",
      "10 cents",
      "3 pence",
      "12 items",
      "500 pesos",              // names several currencies
      "20 francs",              // names several currencies
      "75 kronor",              // names several currencies
      "3 won",                  // an everyday English verb
      "50 dollarsx",            // the word runs into more letters
      "50 dollar5",             // the word runs into a digit
      "50 euro-cent",           // a subunit, not the currency
      "dollars 50",             // the word does not precede the amount
      "50  dollars"             // two spaces, not the single separator
  })
  void testWordsThatAreNotCurrenciesYieldNoMention(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /**
   * Verifies the European notation end to end: dots group digits and a comma marks the
   * fraction, so a German amount is read at its real magnitude rather than as a value a
   * thousand times too small.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1.234,56 EUR; 1234.56; EUR",
      "1.234.567,89 EUR; 1234567.89; EUR",
      "\u20AC1.234,56; 1234.56; EUR",     // U+20AC, the euro sign
      "\u20AC50,25; 50.25; EUR",
      "\u20AC1.500; 1500; EUR",
      "EUR 2.400.000; 2400000; EUR",
      "-\u20AC5,50; -5.50; EUR",
      "\u20AC2,5 million; 2500000.0; EUR",
      "1.250,5 CHF; 1250.5; CHF"
  })
  void testEuropeanNotationShapesCoverTheFullMention(String text, String amount,
      String currency) {
    final CursorMoneyExtractor european = new CursorMoneyExtractor(NumberNotation.LATIN_EU);
    final List<MoneyAmount> mentions = european.extract(text);

    assertEquals(1, mentions.size(), "expected one mention in: " + text);
    assertEquals(new Span(0, text.length()), mentions.get(0).span(), text);
    assertEquals(0, new BigDecimal(amount).compareTo(mentions.get(0).amount()), text);
    assertEquals(currency, mentions.get(0).currency(), text);
  }

  /**
   * Verifies that an amount written in one notation yields no mention under the other:
   * a wrong magnitude in a money layer is worse than a missing one, so the mismatch is
   * fail-closed in both directions.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "$1,234.56; LATIN_EU",
      "1,234.56 USD; LATIN_EU",
      "USD 1,234.56; LATIN_EU",
      "1,234,567.89 USD; LATIN_EU",
      "\u20AC1.234,56; LATIN_US",
      "1.234,56 EUR; LATIN_US",
      "EUR 1.234,56; LATIN_US",
      "1.234.567,89 EUR; LATIN_US"
  })
  void testAmountInTheOtherNotationYieldsNoMention(String text, NumberNotation notation) {
    assertTrue(new CursorMoneyExtractor(notation).extract(text).isEmpty(), text);
  }

  /**
   * Verifies the sharpest case of the notation choice: an amount whose text is valid in
   * both conventions means a thousand times more in one of them, and each extractor
   * reports the value its own notation implies.
   */
  @Test
  void testAmountValidInBothNotationsMeansWhatTheNotationSays() {
    final CursorMoneyExtractor european = new CursorMoneyExtractor(NumberNotation.LATIN_EU);
    assertEquals(0, new BigDecimal("1500")
        .compareTo(european.extract("1.500 EUR").get(0).amount()));
    assertEquals(0, new BigDecimal("1.500")
        .compareTo(extractor.extract("1.500 EUR").get(0).amount()));
  }

  /**
   * Verifies that a region resolves the notation as well as the symbol: a German document
   * is read in the European notation, an Australian one keeps the notation its region
   * writes while resolving the dollar sign to its own currency, and a Swiss one keeps the
   * default symbol table because its currency has no single-character symbol.
   */
  @Test
  void testForRegionResolvesTheNotationOfTheRegion() {
    final CursorMoneyExtractor german = CursorMoneyExtractor.forRegion(Locale.GERMANY);
    assertEquals(0, new BigDecimal("1234.56")
        .compareTo(german.extract("1.234,56 EUR").get(0).amount()));
    assertTrue(german.extract("$1,234.56").isEmpty());

    final CursorMoneyExtractor french = CursorMoneyExtractor.forRegion(Locale.FRANCE);
    assertEquals(0, new BigDecimal("50.25")
        .compareTo(french.extract("50,25 EUR").get(0).amount()));

    final CursorMoneyExtractor australian = CursorMoneyExtractor.forRegion(Locale.of("en", "AU"));
    final MoneyAmount australianAmount = australian.extract("$1,234.56").get(0);
    assertEquals(0, new BigDecimal("1234.56").compareTo(australianAmount.amount()));
    assertEquals("AUD", australianAmount.currency());

    // the Swiss franc has no one-character symbol, so the default table stays in force
    final CursorMoneyExtractor swiss = CursorMoneyExtractor.forRegion(Locale.of("de", "CH"));
    final MoneyAmount swissAmount = swiss.extract("CHF 1,234.50").get(0);
    assertEquals(0, new BigDecimal("1234.50").compareTo(swissAmount.amount()));
    assertEquals("CHF", swissAmount.currency());
    assertEquals("USD", swiss.extract("$5").get(0).currency());
    assertEquals(0, new BigDecimal("1234.50")
        .compareTo(swiss.extract("CHF 1'234.50").get(0).amount()));
  }

  @Test
  void testNotationValidation() {
    assertEquals("notation must not be null", assertThrows(IllegalArgumentException.class,
        () -> new CursorMoneyExtractor((NumberNotation) null)).getMessage());
    assertEquals("notation must not be null", assertThrows(IllegalArgumentException.class,
        () -> new CursorMoneyExtractor(Map.of((int) '$', "USD"), null)).getMessage());
  }

  @Test
  void testCustomSymbolTable() {
    final CursorMoneyExtractor canadian =
        new CursorMoneyExtractor(Map.of((int) '$', "CAD"));
    assertEquals("CAD", canadian.extract("$5").get(0).currency());
  }

  /** Verifies that constructor sorting keeps every symbol aligned with its currency. */
  @Test
  void testCustomSymbolTableKeepsCodesAlignedAfterSorting() {
    final Map<Integer, String> symbols = new HashMap<>();
    symbols.put(0x20B9, "INR");
    symbols.put((int) '$', "CAD");
    symbols.put(0x20AC, "EUR");
    symbols.put(0x00A3, "GBP");
    final CursorMoneyExtractor custom = new CursorMoneyExtractor(symbols);

    final List<MoneyAmount> mentions = custom.extract("$1 \u00A32 \u20AC3 \u20B94");

    assertEquals(List.of("CAD", "GBP", "EUR", "INR"),
        mentions.stream().map(MoneyAmount::currency).toList());
  }

  /** {@return invalid symbol tables paired with the message each is rejected with} */
  private static Stream<Arguments> invalidSymbolTables() {
    final Map<Integer, String> nullCodePoint = new HashMap<>();
    nullCodePoint.put(null, "USD");
    final Map<Integer, String> nullCode = new HashMap<>();
    nullCode.put((int) '$', null);
    return Stream.of(
        Arguments.of(null, "symbolCurrencies must not be null"),
        Arguments.of(Map.of(), "symbolCurrencies must not be null or empty"),
        Arguments.of(nullCodePoint, "symbolCurrencies must not map a null code point"),
        Arguments.of(Map.of(-1, "USD"), "not a valid Unicode code point: -1"),
        Arguments.of(Map.of(Character.MAX_CODE_POINT + 1, "USD"),
            "not a valid Unicode code point: 1114112"),
        Arguments.of(Map.of((int) 'A', "USD"), "not a currency symbol code point: 65"),
        Arguments.of(Map.of((int) '$', "DOLLARS"), "not an ISO 4217 currency code: DOLLARS"),
        Arguments.of(nullCode, "not an ISO 4217 currency code: null"),
        Arguments.of(Map.of(0xFFE5, "CNY", 0x00A5, "JPY"), "symbolCurrencies maps the "
            + "fullwidth and narrow forms of code point 165 to different currencies"));
  }

  /**
   * Verifies that an invalid symbol table is rejected with a message naming the problem.
   *
   * @param symbols The invalid table.
   * @param message The expected message.
   */
  @ParameterizedTest
  @MethodSource("invalidSymbolTables")
  void testCustomSymbolTableValidation(Map<Integer, String> symbols, String message) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new CursorMoneyExtractor(symbols));
    assertEquals(message, e.getMessage());
  }

  /** Verifies that malformed repeated-decimal amounts fail closed in every position. */
  @ParameterizedTest
  @ValueSource(strings = {
      "$1.2.3",
      "USD 1.2.3",
      "1.2.3 USD"
  })
  void testRepeatedDecimalSeparatorYieldsNoMention(String text) {
    assertTrue(extractor.extract(text).isEmpty(), text);
  }

  /** Verifies that a valid locale with no currency fails with the public API exception. */
  @Test
  void testRegionWithoutACurrencyFailsAtTheFactoryBoundary() {
    assertThrows(IllegalArgumentException.class,
        () -> CursorMoneyExtractor.forRegion(Locale.of("", "AQ")));
  }

  /**
   * Verifies the scan around supplementary-plane neighbors: a code point outside the
   * basic multilingual plane before a mention is an ordinary boundary crossed without
   * splitting its surrogate pair, while a supplementary-plane decimal digit directly
   * before the number is read as part of it exactly as an ASCII digit would be.
   */
  @Test
  void testSupplementaryPlaneNeighbors() {
    // U+1F4B0 (money bag) takes two chars; the mention span starts behind it
    final MoneyAmount mention = single("\uD83D\uDCB0$5");
    assertEquals(new Span(2, 4), mention.span());
    assertEquals(0, new BigDecimal("5").compareTo(mention.amount()));

    // U+1D7D9 (mathematical double-struck one) is a decimal digit worth one
    final MoneyAmount mathematical = single("\uD835\uDFD95 USD");
    assertEquals(new Span(0, 7), mathematical.span());
    assertEquals(0, new BigDecimal("15").compareTo(mathematical.amount()));
  }

  /**
   * Verifies that the Indian grouping reads in every digit script and in every money
   * shape: {@code 1,00,000} is one lakh in Arabic-Indic digits as it is in ASCII, before
   * or after the currency.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "1,00,000 USD",
      "USD 1,00,000",
      "\u20B91,00,000",
      "\u0661,\u0660\u0660,\u0660\u0660\u0660 USD"
  })
  void testIndianGroupingReadsInEveryDigitScript(String text) {
    final MoneyAmount mention = single(text);
    assertEquals(new Span(0, text.length()), mention.span(), text);
    assertEquals(0, new BigDecimal("100000").compareTo(mention.amount()), text);
  }

  /**
   * Verifies that an Indian rupee amount in crores keeps its fraction and sign.
   */
  @Test
  void testIndianGroupingKeepsFractionAndSign() {
    final MoneyAmount mention = single("-\u20B912,34,56,789.50");
    assertEquals(0, new BigDecimal("-123456789.50").compareTo(mention.amount()));
    assertEquals("INR", mention.currency());
  }

  @Test
  void testNullTextThrows() {
    assertThrows(IllegalArgumentException.class, () -> extractor.extract(null));
  }

  @Test
  void testMoneyAmountValidation() {
    assertThrows(IllegalArgumentException.class,
        () -> new MoneyAmount(null, BigDecimal.ONE, "USD"));
    assertThrows(IllegalArgumentException.class,
        () -> new MoneyAmount(new Span(0, 1), null, "USD"));
    assertThrows(IllegalArgumentException.class,
        () -> new MoneyAmount(new Span(0, 1), BigDecimal.ONE, " "));
  }

  /**
   * A currency made only of Unicode whitespace is blank, like an ASCII space.
   *
   * @param codePoint A no-break space, an ideographic space or the U+2028 line separator.
   */
  @ParameterizedTest
  @ValueSource(ints = {0x00A0, 0x3000, 0x2028})
  void testMoneyAmountRejectsUnicodeBlankCurrency(int codePoint) {
    final String currency = Character.toString(codePoint);
    assertThrows(IllegalArgumentException.class,
        () -> new MoneyAmount(new Span(0, 1), BigDecimal.ONE, currency));
  }

  /**
   * The extractor for a region reads the currency format of that region, as the JDK
   * writes it: in much of Europe the symbol follows the number behind a no-break space.
   *
   * @param tag The language tag of the region.
   * @param amount The formatted amount, rounded to the minor unit of the currency.
   * @param currency The currency of the region.
   */
  @ParameterizedTest
  @CsvSource({
      "de-DE, 1234.56, EUR", "fr-FR, 1234.56, EUR", "it-IT, 1234.56, EUR",
      "es-ES, 1234.56, EUR", "pt-PT, 1234.56, EUR", "nl-NL, 1234.56, EUR",
      "ru-RU, 1234.56, RUB", "uk-UA, 1234.56, UAH", "kk-KZ, 1234.56, KZT",
      "vi-VN, 1235, VND", "pt-BR, 1234.56, BRL", "tr-TR, 1234.56, TRY",
      "ja-JP, 1235, JPY", "ko-KR, 1235, KRW", "en-IN, 1234.56, INR",
      "de-CH, 1234.56, CHF", "fr-CH, 1234.56, CHF"})
  void testRegionalCurrencyFormat(String tag, String amount, String currency) {
    final Locale region = Locale.forLanguageTag(tag);
    final String formatted =
        NumberFormat.getCurrencyInstance(region).format(new BigDecimal("1234.56"));
    final String text = "Total: " + formatted + ".";
    final List<MoneyAmount> mentions = CursorMoneyExtractor.forRegion(region).extract(text);
    assertEquals(1, mentions.size(), formatted);
    assertEquals(formatted, mentions.getFirst().span().getCoveredText(text).toString());
    assertEquals(0, new BigDecimal(amount).compareTo(mentions.getFirst().amount()), formatted);
    assertEquals(currency, mentions.getFirst().currency());
  }

  /**
   * A symbol behind a space that opens the next number belongs to that number.
   *
   * @param text The text.
   * @param covered The text of the only mention.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "Buy 2 $5 tickets; $5",
      "from 50 \u20AC10 to; \u20AC10",
      "Rows 3 \u00A31,200; \u00A31,200"})
  void testSymbolBeforeTheNextNumberIsNotTheSymbolOfTheLastOne(String text, String covered) {
    assertEquals(covered, single(text).span().getCoveredText(text).toString());
  }

  /**
   * Verifies that the single gap the shapes allow between their parts may be any Unicode
   * whitespace, such as a no-break, narrow no-break, thin, or ideographic space or a tab,
   * and yields the same mention as an ASCII space.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u202F", "\u2009", "\u3000", "\t"})
  void testUnicodeWhitespaceGapMatchesLikeASpace(String gap) {
    for (final String shape : List.of("$ 100", "100 $", "USD 100", "100 USD", "USD 1.2 million",
        "1.2 million dollars", "$3 billion", "1,234.56 \u20AC")) {
      final MoneyAmount expected = single(shape);
      final String text = shape.replace(" ", gap);
      final MoneyAmount mention = single(text);
      assertEquals(expected.span(), mention.span(), text);
      assertEquals(0, expected.amount().compareTo(mention.amount()), text);
      assertEquals(expected.currency(), mention.currency(), text);
    }
  }
}
