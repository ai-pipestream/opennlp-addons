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
import java.util.Locale;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Tests the two written number conventions and their resolution from JDK locale data,
 * plus how the shared scan reads and rejects text in each of them.
 */
public class NumberNotationTest {

  @Test
  void testSeparatorsAreMirrorImages() {
    Assertions.assertEquals(',', NumberNotation.LATIN_US.groupSeparator());
    Assertions.assertEquals('.', NumberNotation.LATIN_US.decimalSeparator());
    Assertions.assertEquals('.', NumberNotation.LATIN_EU.groupSeparator());
    Assertions.assertEquals(',', NumberNotation.LATIN_EU.decimalSeparator());
  }

  @ParameterizedTest
  @EnumSource(NumberNotation.class)
  void testSeparatorsNeverCollide(NumberNotation notation) {
    Assertions.assertNotEquals(notation.groupSeparator(), notation.decimalSeparator());
  }

  /**
   * Verifies the locale resolution against JDK locale data: regions whose decimal
   * separator is a comma read as {@link NumberNotation#LATIN_EU}, every other region as
   * {@link NumberNotation#LATIN_US}. French Canada is in the list because it shows the
   * decision is taken per locale rather than per country neighborhood.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "en-US; LATIN_US",
      "en-GB; LATIN_US",
      "en-AU; LATIN_US",
      "ja-JP; LATIN_US",
      "zh-CN; LATIN_US",
      "hi-IN; LATIN_US",
      "en-CA; LATIN_US",
      "de-DE; LATIN_EU",
      "fr-FR; LATIN_EU",
      "it-IT; LATIN_EU",
      "es-ES; LATIN_EU",
      "nl-NL; LATIN_EU",
      "pt-BR; LATIN_EU",
      "fr-CA; LATIN_EU"
  })
  void testNotationOfLocale(String languageTag, NumberNotation expected) {
    Assertions.assertEquals(expected,
        NumberNotation.forLocale(Locale.forLanguageTag(languageTag)), languageTag);
  }

  /**
   * Verifies that a locale without a country component resolves as well, so callers need
   * not special-case one: the root locale reads in the default notation.
   */
  @Test
  void testLocaleWithoutARegionResolves() {
    Assertions.assertEquals(NumberNotation.LATIN_US, NumberNotation.forLocale(Locale.ROOT));
  }

  @Test
  void testForLocaleValidation() {
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> NumberNotation.forLocale(null));
  }

  /**
   * Verifies the whole point of naming a notation: text that is written the same way
   * means one number in each convention, and both values are normalized to a dot decimal
   * separator whatever the text used.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1.500; 1.500; 1500",
      "1,500; 1500; 1.500",
      "12.345; 12.345; 12345",
      "12,345; 12345; 12.345"
  })
  void testTheSameTextMeansOneNumberPerNotation(String text, String unitedStates,
      String european) {
    final NumberScan.Result us = new NumberScan(NumberNotation.LATIN_US).parse(text, 0, false);
    Assertions.assertEquals(0, new BigDecimal(unitedStates).compareTo(us.value()), text);

    final NumberScan.Result eu = new NumberScan(NumberNotation.LATIN_EU).parse(text, 0, false);
    Assertions.assertEquals(0, new BigDecimal(european).compareTo(eu.value()), text);
  }

  /**
   * Verifies that a number carrying both separators is read as a whole only in the
   * notation it was written in. In the other notation the scan either fails outright or
   * stops inside the text, which is what makes the typed extractors reject it: their
   * mentions must end at a boundary, and a scan that stopped mid-number does not. Reading
   * {@code 1.234,56} as one and a bit is the silent error this behavior prevents.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1.234,56; LATIN_EU; 1234.56",
      "1.234.567,89; LATIN_EU; 1234567.89",
      "1,234.56; LATIN_US; 1234.56",
      "1,234,567.89; LATIN_US; 1234567.89"
  })
  void testTextCarryingBothSeparatorsScansWholeInOneNotationOnly(String text,
      NumberNotation written, String value) {
    final NumberScan.Result scanned = new NumberScan(written).parse(text, 0, false);
    Assertions.assertEquals(0, new BigDecimal(value).compareTo(scanned.value()), text);
    Assertions.assertEquals(text.length(), scanned.end(), text);

    final NumberNotation other =
        written == NumberNotation.LATIN_EU ? NumberNotation.LATIN_US : NumberNotation.LATIN_EU;
    final NumberScan.Result misread = new NumberScan(other).parse(text, 0, false);
    Assertions.assertTrue(misread == null || misread.end() < text.length(),
        () -> "misread as a whole number: " + text);
  }

  /**
   * Verifies that a grouping neither notation knows is never read as a whole number in
   * either of them: the scan fails outright or stops inside the text, and the typed
   * extractors reject what does not end at a boundary. The comma-written Indian grouping
   * is read by the US notation; see {@link NumberScanGroupingTest}.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "1.00.000",             // Indian grouping written with dots
      "12,3456,789",          // groups of four
      "12.3456.789"           // groups of four in the other notation
  })
  void testGroupingNeitherNotationKnowsIsNeverReadWhole(String text) {
    for (final NumberNotation notation : NumberNotation.values()) {
      final NumberScan.Result scanned = new NumberScan(notation).parse(text, 0, false);
      Assertions.assertTrue(scanned == null || scanned.end() < text.length(),
          () -> "read as a whole number in " + notation + ": " + text);
    }
  }

  /**
   * Verifies that a second decimal separator continues the malformed number instead of
   * ending a valid prefix. Typed extractors must not report that prefix as an amount.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1.2.3; LATIN_US",
      "1,2,3; LATIN_EU"
  })
  void testRepeatedDecimalSeparatorRejectsTheWholeScan(String text,
      NumberNotation notation) {
    Assertions.assertNull(new NumberScan(notation).parse(text, 0, false), text);
  }

  /**
   * Verifies that a digit run too long to be a group is read as a fraction where the
   * separator marks one and rejected where it groups digits: {@code 1,2345} is a fraction
   * in the European notation and no number at all in the other, since a comma there
   * promises a group of exactly three digits.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "1,2345; LATIN_EU; 1.2345",
      "1.2345; LATIN_US; 1.2345"
  })
  void testOverLongGroupIsAFractionInTheOtherNotation(String text, NumberNotation fraction,
      String value) {
    final NumberScan.Result scanned = new NumberScan(fraction).parse(text, 0, false);
    Assertions.assertEquals(0, new BigDecimal(value).compareTo(scanned.value()), text);

    final NumberNotation grouping =
        fraction == NumberNotation.LATIN_EU ? NumberNotation.LATIN_US : NumberNotation.LATIN_EU;
    Assertions.assertNull(new NumberScan(grouping).parse(text, 0, false), text);
  }

  /**
   * Verifies the tail guard: digits directly behind a separator that itself follows a
   * digit never seed a scan of their own, whichever role that separator plays in the
   * notation. This is what keeps a restarted scan from reporting the tail {@code 000} of
   * {@code 1,00,000} or the {@code 3} of a version {@code 1.2.3} as a number of its own.
   * A group of three behind a word space and a leading group of one to three digits, as
   * in {@code 1 000}, continues a number grouped with spaces; behind a year it does not.
   */
  @Test
  void testTailOfAnEarlierNumberIsRecognizedInEachNotation() {
    for (final NumberNotation notation : NumberNotation.values()) {
      Assertions.assertTrue(new NumberScan(notation).continuesNumber("1,00,000", 5),
          notation.name());
      Assertions.assertTrue(new NumberScan(notation).continuesNumber("1.00.000", 5),
          notation.name());
      Assertions.assertTrue(new NumberScan(notation).continuesNumber("1.2.3", 4),
          notation.name());
      Assertions.assertTrue(new NumberScan(notation).continuesNumber("1 000", 2),
          notation.name());
      Assertions.assertFalse(new NumberScan(notation).continuesNumber("2026 100", 5),
          notation.name());
      Assertions.assertFalse(new NumberScan(notation).continuesNumber("1 0000", 2),
          notation.name());
      Assertions.assertFalse(new NumberScan(notation).continuesNumber("1\t000", 2),
          notation.name());
      Assertions.assertFalse(new NumberScan(notation).continuesNumber(",000", 1),
          notation.name());
      Assertions.assertFalse(new NumberScan(notation).continuesNumber("id,000", 3),
          notation.name());
    }
  }

  @Test
  void testScannerRequiresANotation() {
    final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
        () -> new NumberScan(null));
    Assertions.assertEquals("notation must not be null", e.getMessage());
  }
}
