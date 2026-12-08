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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.Span;

import static opennlp.tools.money.EcbFxRatesTestSupport.assertRate;
import static opennlp.tools.money.EcbFxRatesTestSupport.load;

/** Tests CSV structure, rate values, decoding, and stream ownership with synthetic data. */
class EcbFxRatesValidationTest {

  private static final LocalDate DATE = LocalDate.of(2026, 7, 14);

  /**
   * Both lookup methods reject missing or blank currency codes.
   *
   * @param code The invalid code.
   * @throws IOException Thrown if loading fails.
   */
  @ParameterizedTest
  @NullAndEmptySource
  @ValueSource(strings = {" ", "\t", "\u00A0", "\u3000", "\u2028"})
  void testInvalidLookupCode(String code) throws IOException {
    final EcbFxRates rates = load("Date,USD\n2026-07-14,1.25\n");
    final MoneyAmount source = new MoneyAmount(new Span(0, 1), BigDecimal.ONE, "EUR");
    Assertions.assertThrows(IllegalArgumentException.class, () -> rates.rate(code, "USD", DATE));
    Assertions.assertThrows(IllegalArgumentException.class, () -> rates.rate("EUR", code, DATE));
    Assertions.assertThrows(IllegalArgumentException.class, () -> rates.convert(source, code, DATE));
  }

  /**
   * Both lookup methods reject a missing date before searching the table.
   *
   * @throws IOException Thrown if loading fails.
   */
  @Test
  void testMissingLookupDate() throws IOException {
    final EcbFxRates rates = load("Date,USD\n2026-07-14,1.25\n");
    final MoneyAmount source = new MoneyAmount(new Span(0, 1), BigDecimal.ONE, "EUR");
    Assertions.assertThrows(IllegalArgumentException.class, () -> rates.rate("EUR", "USD", null));
    Assertions.assertThrows(IllegalArgumentException.class, () -> rates.convert(source, "USD", null));
  }

  /**
   * Supplies headers that define ambiguous or unnamed currency columns.
   *
   * @return The invalid headers and the expected messages.
   */
  private static Stream<Arguments> invalidHeaders() {
    return Stream.of(
        Arguments.of("Date,", "line 1: reference history header must name a currency"),
        Arguments.of("Date,,", "line 1: invalid reference history currency code: "),
        Arguments.of("Date,USD,USD", "line 1: duplicate reference history currency code: USD"),
        Arguments.of("Date,USD, USD ", "line 1: duplicate reference history currency code: USD"),
        Arguments.of("Date,USD,,JPY", "line 1: invalid reference history currency code: "),
        Arguments.of("Date,usd", "line 1: invalid reference history currency code: usd"),
        Arguments.of("Date,US", "line 1: invalid reference history currency code: US"),
        Arguments.of("Date,USDX", "line 1: invalid reference history currency code: USDX"),
        Arguments.of("Date,US1", "line 1: invalid reference history currency code: US1"),
        Arguments.of("Date,US\u0301", "line 1: invalid reference history currency code: US\u0301"),
        Arguments.of("Date,\u20ACUR", "line 1: invalid reference history currency code: \u20ACUR"));
  }

  /**
   * Invalid headers cannot define ambiguous or unnamed currency columns.
   *
   * @param header The invalid CSV header.
   * @param message The expected error message.
   */
  @ParameterizedTest
  @MethodSource("invalidHeaders")
  void testInvalidHeader(String header, String message) {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load(header + "\n2026-07-14,1.2,1.2,1.2\n"));
    Assertions.assertEquals(message, error.getMessage());
  }

  /**
   * All declared columns must be present; only one optional empty final column is allowed.
   *
   * @param row The invalid data row for a Date,USD,JPY header.
   */
  @ParameterizedTest
  @ValueSource(strings = {"2026-07-14", "2026-07-14,1.2", "2026-07-14,1.2,150,extra",
      "2026-07-14,1.2,150,,", "2026-07-14,1.2,150, , "})
  void testInvalidColumnCount(String row) {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load("Date,USD,JPY,\n" + row + "\n"));
    Assertions.assertEquals("line 2: expected 3 reference history columns in row: " + row,
        error.getMessage());
  }

  /**
   * Duplicate dates cannot replace a previously loaded quote.
   *
   * @param secondValue The repeated or conflicting quote on the same date.
   */
  @ParameterizedTest
  @ValueSource(strings = {"1.2", "1.3", "N/A"})
  void testDuplicateDate(String secondValue) {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load("Date,USD\n2026-07-14,1.2\n2026-07-14," + secondValue + "\n"));
    Assertions.assertEquals("line 3: duplicate reference history date: 2026-07-14",
        error.getMessage());
  }

  /**
   * Quotes must be positive.
   *
   * @param value The zero or negative quote.
   */
  @ParameterizedTest
  @ValueSource(strings = {"0", "0.0000", "-0", "-0.0000", "0E+20", "-1", "-0.001"})
  void testNonPositiveRate(String value) {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load("Date,USD\n2026-07-14," + value + "\n"));
    Assertions.assertEquals("line 2: reference history rate must be positive for USD in row: "
        + "2026-07-14," + value, error.getMessage());
  }

  /**
   * Quotes must be decimal values.
   *
   * @param value The quote that is no decimal.
   */
  @ParameterizedTest
  @ValueSource(strings = {"NaN", "Infinity", "1.2x", "1.2.3"})
  void testNonDecimalRate(String value) {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load("Date,USD\n2026-07-14," + value + "\n"));
    Assertions.assertEquals("line 2: not a reference history rate for USD: " + value
        + " in row: 2026-07-14," + value, error.getMessage());
  }

  /**
   * An explicit euro quote cannot contradict the implicit base rate of one.
   *
   * @param value The contradictory euro quote.
   */
  @ParameterizedTest
  @ValueSource(strings = {"0.9", "1.1", "2"})
  void testInvalidBaseRate(String value) {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load("Date,EUR,USD\n2026-07-14," + value + ",1.2\n"));
    Assertions.assertEquals("line 2: reference history EUR rate must equal 1 in row: 2026-07-14,"
        + value + ",1.2", error.getMessage());
  }

  /**
   * Format errors name the line, counting blank lines and the header.
   */
  @Test
  void testErrorNamesTheLine() {
    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> load("Date,USD\r\n\r\n2026-07-15,1.2\r\n \r\n2026-07-14,x\r\n"));
    Assertions.assertEquals("line 5: not a reference history rate for USD: x in row: 2026-07-14,x",
        error.getMessage());
  }

  /**
   * Optional trailing commas, missing quotes, whitespace, and historical codes remain valid.
   *
   * @param csv A valid synthetic reference table.
   * @throws IOException Thrown if loading fails.
   */
  @ParameterizedTest
  @ValueSource(strings = {"Date,USD,JPY,\n2026-07-14,1.2,N/A,\n",
      "Date,USD,JPY\n2026-07-14,1.2,N/A\n", "Date,USD,JPY,\n2026-07-14,1.2,\n",
      "Date,USD,JPY\n2026-07-14,1.2,,\n", "Date, USD , JPY ,\r\n2026-07-14, 1.2 , ,\r\n",
      "Date,USD,EEK\n2026-07-14,1.2,N/A\n", "Date,EUR,USD\n2026-07-14,1.0000,1.2\n"})
  void testSupportedLayout(String csv) throws IOException {
    final EcbFxRates rates = load(csv);
    assertRate("1.2", rates.rate("EUR", "USD", DATE));
    Assertions.assertTrue(rates.rate("EUR", "JPY", DATE).isEmpty());
  }

  /**
   * A UTF-8 byte order mark before the header, as spreadsheet programs write it, is no
   * part of the header.
   *
   * @throws IOException Thrown if loading fails.
   */
  @Test
  void testByteOrderMarkBeforeTheHeader() throws IOException {
    final EcbFxRates rates = load("\uFEFFDate,USD\n2026-07-14,1.2\n");
    assertRate("1.2", rates.rate("EUR", "USD", DATE));
  }

  /**
   * Positive scientific notation remains accepted as a decimal quote.
   *
   * @param value The supported BigDecimal value.
   * @throws IOException Thrown if loading fails.
   */
  @ParameterizedTest
  @ValueSource(strings = {"1E-30", "1E+30", "+1.25", ".125"})
  void testPositiveDecimalForms(String value) throws IOException {
    final EcbFxRates rates = load("Date,USD\n2026-07-14," + value + "\n");
    assertRate(value, rates.rate("EUR", "USD", DATE));
  }

  /**
   * Malformed UTF-8 is not replaced with a character in a parsed field.
   *
   * @param suffix Whether to insert invalid bytes after a complete data record.
   */
  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testMalformedUtf8(boolean suffix) {
    final byte[] prefix = (suffix ? "Date,USD\n2026-07-14,1.2\n" : "Date,US")
        .getBytes(StandardCharsets.UTF_8);
    final byte[] bytes = java.util.Arrays.copyOf(prefix, prefix.length + 1);
    bytes[prefix.length] = (byte) 0xC3;
    final TrackingStream in = new TrackingStream(bytes);
    Assertions.assertThrows(IOException.class, () -> EcbFxRates.load(in));
    Assertions.assertFalse(in.closed);
  }

  /**
   * Stream ownership remains with the source on both success and invalid content.
   *
   * @param valid Whether to provide valid input.
   * @throws IOException Thrown if reading valid input fails.
   */
  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testStreamOwnership(boolean valid) throws IOException {
    final TrackingStream in = new TrackingStream((valid
        ? "Date,USD\n2026-07-14,1.2\n" : "Date,USD\n2026-07-14,broken\n")
        .getBytes(StandardCharsets.UTF_8));
    if (valid) {
      EcbFxRates.load(in);
    } else {
      Assertions.assertThrows(InvalidFormatException.class, () -> EcbFxRates.load(in));
    }
    Assertions.assertFalse(in.closed);
  }

  /** I/O failures propagate without closing the input stream. */
  @Test
  void testReadFailure() {
    final IOException failure = new IOException("test read failure");
    final InputStream in = new InputStream() {
      /** {@inheritDoc} */
      @Override
      public int read() throws IOException {
        throw failure;
      }

      /** {@inheritDoc} */
      @Override
      public void close() {
        Assertions.fail("load must not close its input");
      }
    };
    Assertions.assertSame(failure, Assertions.assertThrows(IOException.class, () -> EcbFxRates.load(in)));
  }

  /**
   * File loading uses the same validation as stream loading.
   *
   * @param directory The temporary directory.
   * @throws IOException Thrown if fixture creation or reading fails.
   */
  @Test
  void testPathLoading(@TempDir Path directory) throws IOException {
    final Path path = directory.resolve("rates.csv");
    Files.writeString(path, "Date,USD\n2026-07-14,1.2\n", StandardCharsets.UTF_8);
    assertRate("1.2", EcbFxRates.load(path).rate("EUR", "USD", DATE));
    Assertions.assertThrows(IOException.class, () -> EcbFxRates.load(directory.resolve("missing.csv")));
  }

  /** Tracks close calls without changing byte-stream behavior. */
  private static final class TrackingStream extends ByteArrayInputStream {

    private boolean closed;

    /**
     * Initializes the stream.
     *
     * @param bytes The content to read.
     */
    private TrackingStream(byte[] bytes) {
      super(bytes);
    }

    /** {@inheritDoc} */
    @Override
    public void close() throws IOException {
      closed = true;
      super.close();
    }
  }
}
