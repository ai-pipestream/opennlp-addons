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

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Tests the digit groupings beyond the two Latin notations: Indian lakh and crore groups,
 * space and apostrophe groups, Arabic separators, and scientific-notation exponents.
 */
class NumberScanGroupingTest {

  /**
   * Scans a whole text and checks that the scan covers it and yields the value.
   *
   * @param notation The notation to scan in.
   * @param text The number.
   * @param value The expected value.
   */
  private static void assertWhole(NumberNotation notation, String text, String value) {
    final NumberScan.Result scanned = new NumberScan(notation).parse(text, 0, true);
    Assertions.assertNotNull(scanned, () -> notation + ": " + text);
    Assertions.assertEquals(text.length(), scanned.end(), () -> notation + ": " + text);
    Assertions.assertEquals(0, new BigDecimal(value).compareTo(scanned.value()),
        () -> notation + ": " + text + " read as " + scanned.value());
  }

  /**
   * Checks that no scan reads the whole text: the scan fails or stops inside it, which the
   * typed extractors reject.
   *
   * @param notation The notation to scan in.
   * @param text The malformed number.
   */
  private static void assertNotWhole(NumberNotation notation, String text) {
    final NumberScan.Result scanned = new NumberScan(notation).parse(text, 0, true);
    Assertions.assertTrue(scanned == null || scanned.end() < text.length(),
        () -> notation + " read " + text + " whole as " + scanned.value());
  }

  /**
   * Verifies the Indian grouping in the US notation: one or two leading digits, groups of
   * two, and a final group of three, with an optional fraction and scale suffix.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1,00,000; 100000",
      "12,34,567; 1234567",
      "12,34,567.89; 1234567.89",
      "1,23,45,678; 12345678",
      "99,99,99,999.5; 999999999.5",
      "1,00,000k; 100000000",
      "\u0967,\u0966\u0966,\u0966\u0966\u0966; 100000",
      "\u0661,\u0660\u0660,\u0660\u0660\u0660; 100000"
  })
  void testIndianGrouping(String text, String value) {
    assertWhole(NumberNotation.LATIN_US, text, value);
    assertNotWhole(NumberNotation.LATIN_EU, text);
  }

  /**
   * Verifies that a malformed comma grouping is still rejected whole in the US notation,
   * and the dotted Indian shape in the European one.
   */
  @ParameterizedTest
  @ValueSource(strings = {"1,23", "12,34", "123,45,678", "1,000,00", "12,3456,789",
      "1,00,0000", "1,00,00"})
  void testMalformedCommaGroupingIsRejected(String text) {
    assertNotWhole(NumberNotation.LATIN_US, text);
  }

  /**
   * Verifies that the European notation reads no Indian grouping.
   */
  @ParameterizedTest
  @ValueSource(strings = {"1.00.000", "12.34.567", "123,45,678"})
  void testEuropeanNotationReadsNoIndianGrouping(String text) {
    assertNotWhole(NumberNotation.LATIN_EU, text);
  }

  /**
   * Verifies the space and apostrophe groups, in both notations: a no-break space (U+00A0,
   * the figure space U+2007, or the narrow U+202F), a six-per-em, punctuation, thin, or
   * hair space (U+2006, U+2008, U+2009, U+200A), an apostrophe, or a right single quote
   * between groups of three. With such a group the dot and the comma both mark the
   * fraction, since neither can be a group separator any more.
   *
   * @param notation The notation to scan in.
   */
  @ParameterizedTest
  @EnumSource(NumberNotation.class)
  void testSpaceAndApostropheGroups(NumberNotation notation) {
    for (final String sep : new String[] {"\u00A0", "\u2007", "\u202F", "\u2006", "\u2008",
        "\u2009", "\u200A", "'", "\u2019"}) {
      assertWhole(notation, "1" + sep + "000", "1000");
      assertWhole(notation, "1" + sep + "234" + sep + "567", "1234567");
      assertWhole(notation, "1" + sep + "234.56", "1234.56");
      assertWhole(notation, "1" + sep + "350,75", "1350.75");
      for (final String bad : new String[] {"1" + sep + "23", "1" + sep + "2345",
          "1" + sep + "234" + sep + "56", "1234" + sep + "567"}) {
        assertNotWhole(notation, bad);
      }
    }
  }

  /**
   * Verifies that a word space, such as an ASCII, en, or ideographic space, between a
   * leading group of one to three digits and a group of three rejects the scan: the text
   * may be a number grouped with spaces, and reading only the leading group would report
   * a partial value. A leading run of four digits, as in a year, is no group, so the scan
   * reads it and stops at the space.
   *
   * @param space The word space between the digit runs.
   */
  @ParameterizedTest
  @ValueSource(strings = {" ", "\u2002", "\u3000"})
  void testWordSpaceBeforeAGroupOfThreeRejectsTheScan(String space) {
    for (final NumberNotation notation : NumberNotation.values()) {
      final NumberScan scan = new NumberScan(notation);
      for (final String text : new String[] {"1" + space + "000", "12" + space + "345",
          "999" + space + "000" + space + "000", "1" + space + "000 million"}) {
        Assertions.assertNull(scan.parse(text, 0, true), () -> notation + ": " + text);
      }
      Assertions.assertEquals(4, scan.parse("2026" + space + "100", 0, true).end());
      Assertions.assertEquals(1, scan.parse("5" + space + "10", 0, true).end());
      Assertions.assertEquals(1, scan.parse("5" + space + "1000", 0, true).end());
    }
  }

  /**
   * Verifies that a space group keeps a following scale word, written after one more
   * space of any kind.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u2009", "\u202F"})
  void testSpaceGroupTakesAScaleWord(String sep) {
    assertWhole(NumberNotation.LATIN_US, "1" + sep + "200" + sep + "million", "1200000000");
  }

  /**
   * Verifies that one number uses one group separator: a comma group continued by a
   * space group, or the reverse, is no number.
   */
  @ParameterizedTest
  @ValueSource(strings = {"1,234\u00A0567", "1\u00A0234,567,890", "1'234\u2009567"})
  void testMixedGroupSeparatorsAreRejected(String text) {
    assertNotWhole(NumberNotation.LATIN_US, text);
  }

  /**
   * Verifies the Arabic separators, U+066C between groups of three and U+066B before the
   * fraction, in ASCII, Arabic-Indic, and Extended Arabic-Indic digits.
   *
   * @param notation The notation to scan in.
   */
  @ParameterizedTest
  @EnumSource(NumberNotation.class)
  void testArabicSeparators(NumberNotation notation) {
    assertWhole(notation, "1\u066C234", "1234");
    assertWhole(notation, "1\u066B5", "1.5");
    assertWhole(notation, "1\u066C234\u066B56", "1234.56");
    assertWhole(notation,
        "\u0661\u066C\u0662\u0663\u0664\u066B\u0665\u0666", "1234.56");
    assertWhole(notation, "\u06F1\u06F2\u06F3\u066B\u06F4", "123.4");
    assertNotWhole(notation, "1\u066C23");
    assertNotWhole(notation, "1\u066B2\u066B3");
  }

  /**
   * Verifies scientific notation in the US notation: an {@code e} or {@code E}, an
   * optional sign, and digits scale the mantissa by a power of ten.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1e3; 1000",
      "1E3; 1000",
      "1e+3; 1000",
      "1e-3; 0.001",
      "1E-03; 0.001",
      "2.5e-3; 0.0025",
      "2,500e+3; 2500000",
      "0e-3; 0",
      "0.0e5; 0"
  })
  void testScientificNotation(String text, String value) {
    assertWhole(NumberNotation.LATIN_US, text, value);
  }

  /**
   * Verifies scientific notation in the European notation.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {"2,5e-3; 0.0025", "2.500e+3; 2500000"})
  void testScientificNotationInTheEuropeanNotation(String text, String value) {
    assertWhole(NumberNotation.LATIN_EU, text, value);
  }

  /**
   * Verifies that a malformed or chained exponent, a separator before the marker, a
   * letter behind the exponent, a scale suffix behind it, or an exponent too long to be
   * meant rejects the whole number.
   *
   * @param notation The notation to scan in.
   */
  @ParameterizedTest
  @EnumSource(NumberNotation.class)
  void testMalformedExponentIsRejected(NumberNotation notation) {
    for (final String bad : new String[] {"1.e-3", "1,e3", "1e-3e-4", "4e5x", "1e3k",
        "1e99999", "1e-99999"}) {
      assertNotWhole(notation, bad);
    }
  }

  /**
   * Verifies that a positive exponent yields a plain integer value and a negative one a
   * plain fraction, never an exponent form that would print as {@code 1E+3}.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {"1e3; 1000", "2.5e1; 25", "1e-3; 0.001",
      "0e-3; 0.000"})
  void testExponentValueIsPlain(String text, String plain) {
    final NumberScan.Result scanned =
        new NumberScan(NumberNotation.LATIN_US).parse(text, 0, false);
    Assertions.assertEquals(plain, scanned.value().toString(), text);
  }
}
