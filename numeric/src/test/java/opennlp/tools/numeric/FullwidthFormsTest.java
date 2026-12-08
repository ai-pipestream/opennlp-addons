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

package opennlp.tools.numeric;

import java.math.BigDecimal;
import java.time.LocalDate;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.extraction.NumberNotation;
import opennlp.tools.extraction.NumberScan;
import opennlp.tools.money.CursorMoneyExtractor;
import opennlp.tools.money.MoneyAmount;
import opennlp.tools.quantity.CursorQuantityExtractor;
import opennlp.tools.quantity.Quantity;
import opennlp.tools.temporal.CursorTemporalExtractor;
import opennlp.tools.temporal.TemporalExpression;
import opennlp.tools.util.Span;

/**
 * Tests that the fullwidth forms East Asian text writes digits, separators, signs,
 * currency symbols, codes, and units in read like their ASCII and narrow counterparts,
 * with spans on the original fullwidth text.
 */
class FullwidthFormsTest {

  private static final LocalDate REFERENCE = LocalDate.of(2026, 7, 14);

  /**
   * Verifies fullwidth amounts: digits with a fullwidth comma or full stop, the fullwidth
   * dollar, yen, and pound signs, a fullwidth ISO code, and a fullwidth hyphen-minus.
   *
   * @param text The fullwidth amount, which the mention covers whole.
   * @param amount The expected amount.
   * @param currency The expected ISO 4217 code.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "１，０００ USD; 1000; USD",
      "＄１００; 100; USD",
      "￥１，０００; 1000; JPY",
      "￡３．５０; 3.50; GBP",
      "ＵＳＤ ５; 5; USD",
      "－＄５; -5; USD"
  })
  void testFullwidthAmounts(String text, String amount, String currency) {
    final List<MoneyAmount> mentions = new CursorMoneyExtractor().extract(text);
    Assertions.assertEquals(1, mentions.size(), text);
    Assertions.assertEquals(new Span(0, text.length()), mentions.getFirst().span(), text);
    Assertions.assertEquals(0, new BigDecimal(amount).compareTo(mentions.getFirst().amount()),
        text);
    Assertions.assertEquals(currency, mentions.getFirst().currency(), text);
  }

  /**
   * Verifies fullwidth quantities: a fullwidth percent sign and fullwidth unit letters.
   *
   * @param text The fullwidth quantity, which the mention covers whole.
   * @param value The expected value.
   * @param unit The expected unit, in its ASCII form.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "５０％; 50; %",
      "３ｋｇ; 3; kg",
      "１２．５ ＧＢ; 12.5; GB"
  })
  void testFullwidthQuantities(String text, String value, String unit) {
    final List<Quantity> mentions = new CursorQuantityExtractor().extract(text);
    Assertions.assertEquals(1, mentions.size(), text);
    Assertions.assertEquals(new Span(0, text.length()), mentions.getFirst().span(), text);
    Assertions.assertEquals(0, new BigDecimal(value).compareTo(mentions.getFirst().value()),
        text);
    Assertions.assertEquals(unit, mentions.getFirst().unit(), text);
  }

  /**
   * Verifies fullwidth calendar mentions: an ISO date with fullwidth digits and hyphens,
   * and a relative count in fullwidth digits.
   *
   * @param text The fullwidth mention, which the result covers whole.
   * @param value The expected normalized value.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "２０２６－０７－１４; 2026-07-14",
      "in ３ days; 2026-07-17"
  })
  void testFullwidthDates(String text, String value) {
    final List<TemporalExpression> mentions =
        new CursorTemporalExtractor().extract(text, REFERENCE);
    Assertions.assertEquals(1, mentions.size(), text);
    Assertions.assertEquals(new Span(0, text.length()), mentions.getFirst().span(), text);
    Assertions.assertEquals(value, mentions.getFirst().value(), text);
  }

  /**
   * Verifies that a region whose currency the JDK writes with the fullwidth yen sign maps
   * both widths of the sign to its currency: Chinese text means yuan by either sign, and
   * Japanese text yen.
   *
   * @param tag The language tag of the region.
   * @param currency The currency both widths of the sign denote there.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {"yue-Hans-CN; CNY", "ja-JP; JPY"})
  void testRegionalFullwidthYenSign(String tag, String currency) {
    final CursorMoneyExtractor regional =
        CursorMoneyExtractor.forRegion(Locale.forLanguageTag(tag));
    Assertions.assertEquals(currency, regional.extract("\uFFE55").getFirst().currency());
    Assertions.assertEquals(currency, regional.extract("\u00A55").getFirst().currency());
  }

  /** Verifies that a custom table and a custom unit set given in fullwidth forms apply. */
  @Test
  void testFullwidthCustomSymbolAndUnit() {
    final CursorMoneyExtractor money = new CursorMoneyExtractor(Map.of(0xFF04, "HKD"));
    Assertions.assertEquals("HKD", money.extract("$5").getFirst().currency());
    Assertions.assertEquals("HKD", money.extract("\uFF045").getFirst().currency());
    final List<Quantity> quantities =
        new CursorQuantityExtractor(Set.of("\uFF42\uFF42\uFF4C")).extract("5 bbl");
    Assertions.assertEquals("bbl", quantities.getFirst().unit());
  }

  /**
   * Verifies that folding keeps offsets: text without a fullwidth form is returned as is,
   * and the fullwidth macron, whose compatibility form is two characters, is kept.
   */
  @Test
  void testFoldWidthsKeepsOffsets() {
    final NumberScan scan = new NumberScan(NumberNotation.LATIN_US);
    final String plain = "Paid $5 for 3 kg.";
    Assertions.assertSame(plain, scan.foldWidths(plain));
    Assertions.assertEquals("$1,000\uFFE3", scan.foldWidths("\uFF04\uFF11\uFF0C\uFF10\uFF10\uFF10\uFFE3")
        .toString());
  }
}
