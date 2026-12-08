/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements. See the NOTICE file distributed with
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
package opennlp.geo;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.WhitespaceMode;

import static opennlp.geo.PlaceProfilesTestSupport.load;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests the profile table format: accepted layouts, malformed content and stream handling. */
class PlaceProfilesValidationTest {

  /** The message for a header that does not start with {@code id} or names no metric. */
  private static final String BAD_HEADER = "line 1: the header must be id, then at least one metric";

  /** The message for content without a header line. */
  private static final String NO_HEADER = "the profile table has no header";

  /** The message for a header without data lines. */
  private static final String NO_PLACES = "the profile table lists no places";

  /**
   * {@return malformed tables, each with the message of the format failure it produces}
   */
  static Stream<Arguments> malformedTables() {
    return Stream.of(
        Arguments.of("", NO_HEADER),
        Arguments.of("# note\n\n   # indented note\n", NO_HEADER),
        Arguments.of("id\n", BAD_HEADER),
        Arguments.of("name\tv\na\t1\n", BAD_HEADER),
        Arguments.of("ID\tv\na\t1\n", BAD_HEADER),
        Arguments.of("# measurements\n\nid\nlonely\n",
            "line 3: the header must be id, then at least one metric"),
        Arguments.of("id\t \na\t1\n", "line 1: empty metric name in column 2"),
        Arguments.of("id\tpopulation\t\tarea\na\t1\tnot-a-number\t3\n",
            "line 1: empty metric name in column 3"),
        Arguments.of("id\tv\t\na\t1\t2\n", "line 1: empty metric name in column 3"),
        Arguments.of("id\tvalue\tvalue\na\t1\t2\n",
            "line 1: duplicate metric name in column 3: value"),
        Arguments.of("id\tv\n", NO_PLACES),
        Arguments.of("id\tv\n# a comment\n\n", NO_PLACES),
        Arguments.of("id\tv\na\t1\t2\n", "line 2 has 3 columns, expected 2"),
        Arguments.of("id\ta\tb\nlonely\t1\n", "line 2 has 2 columns, expected 3"),
        Arguments.of("id\tv\n \t1\n", "line 2: empty id"),
        Arguments.of("id\ta\tb\ndup\t100\t100\ndup\t1\t2\n", "line 3: duplicate id: dup"),
        Arguments.of("# measurements\n\nid\tdensity\tincome\na\t1\t\n",
            "line 4: empty value in column 3 (income)"),
        Arguments.of("id\tx\ty\nnorth\t1\tNaN\n", "line 2: non-finite value in column 3 (y): NaN"),
        Arguments.of("id\tv\na\tInfinity\n", "line 2: non-finite value in column 2 (v): Infinity"),
        Arguments.of("id\tv\na\t-Infinity\n",
            "line 2: non-finite value in column 2 (v): -Infinity"),
        Arguments.of("id\tv\na\t1e400\n", "line 2: non-finite value in column 2 (v): 1e400"),
        Arguments.of("id\tv\na\tnot-a-number\n",
            "line 2: malformed value in column 2 (v): not-a-number"),
        Arguments.of("id\tv\na\t1,5\n", "line 2: malformed value in column 2 (v): 1,5"),
        Arguments.of("id\tv\na\t0x1.8p1\n", "line 2: malformed value in column 2 (v): 0x1.8p1"),
        Arguments.of("id\tv\na\t0X10P0\n", "line 2: malformed value in column 2 (v): 0X10P0"),
        Arguments.of("id\tv\na\t1.0f\n", "line 2: malformed value in column 2 (v): 1.0f"),
        Arguments.of("id\tv\na\t1.0F\n", "line 2: malformed value in column 2 (v): 1.0F"),
        Arguments.of("id\tv\na\t1.0d\n", "line 2: malformed value in column 2 (v): 1.0d"),
        Arguments.of("id\tv\na\t1.0D\n", "line 2: malformed value in column 2 (v): 1.0D"),
        Arguments.of("id\tv\na\t\u0661\u0662\n",
            "line 2: malformed value in column 2 (v): \u0661\u0662"),
        Arguments.of("id\tv\na\t\u0967\u0968\n",
            "line 2: malformed value in column 2 (v): \u0967\u0968"),
        Arguments.of("id\tv\na\t\uFF11\uFF12\n",
            "line 2: malformed value in column 2 (v): \uFF11\uFF12"),
        Arguments.of("id\tv\na\t\uD835\uDFCF\n",
            "line 2: malformed value in column 2 (v): \uD835\uDFCF"),
        Arguments.of("id\tv\na\t\u22121\n", "line 2: malformed value in column 2 (v): \u22121"),
        Arguments.of("id\tv\na\t1\u200B\n", "line 2: malformed value in column 2 (v): 1\u200B"),
        Arguments.of("id\t\u4EBA\u53E3\na\tx\n",
            "line 2: malformed value in column 2 (\u4EBA\u53E3): x"),
        Arguments.of("id\tv\n\u0915\u0940\t1\n\u0915\u0940\t2\n",
            "line 3: duplicate id: \u0915\u0940"));
  }

  /**
   * Rejects malformed content with the format exception, naming the line and, for a metric
   * cell, its column and metric.
   *
   * @param table The malformed table.
   * @param message The expected failure message.
   */
  @ParameterizedTest
  @MethodSource("malformedTables")
  void testMalformedTable(String table, String message) {
    assertEquals(message, assertThrows(InvalidFormatException.class, () -> load(table))
        .getMessage());
  }

  /**
   * Rejects a value padded with control characters. They are not Unicode whitespace, so
   * they stay in the cell, although {@link Double#parseDouble(String)} would drop them.
   *
   * @param cell The padded value.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00001", "1\u0000", "\u001F2", "2\u001C", "\u00072.5", "2.5\u001B"})
  void testControlCharactersAroundAValue(String cell) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> load("id\tv\na\t" + cell + "\nb\t3\n"));
    assertEquals("line 2: malformed value in column 2 (v): " + cell, error.getMessage());
  }

  /**
   * Rejects repeated identifiers after surrounding Unicode whitespace is removed.
   *
   * @param duplicate The repeated identifier.
   */
  @ParameterizedTest
  @ValueSource(strings = {"a", " a ", "\u00A0a\u00A0", "\u3000a\u3000", "\u2003a\u202F",
      "\u1680a\u205F", "\u2028a\u2029"})
  void testDuplicatePlaceIds(String duplicate) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> load("id\tvalue\na\t1\n" + duplicate + "\t2\n"));
    assertEquals("line 3: duplicate id: a", error.getMessage());
  }

  /**
   * Rejects repeated metric names after surrounding whitespace is removed.
   *
   * @param duplicate The repeated metric name.
   */
  @ParameterizedTest
  @ValueSource(strings = {"value", " value ", "\u00A0value\u00A0"})
  void testDuplicateMetricNames(String duplicate) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> load("id\tvalue\t" + duplicate + "\na\t1\t2\n"));
    assertEquals("line 1: duplicate metric name in column 3: value", error.getMessage());
  }

  /**
   * Identifies an empty metric cell by line, column, and metric name.
   *
   * @param cell The empty or whitespace-only cell.
   */
  @ParameterizedTest
  @ValueSource(strings = {"", " ", "\u00A0", "\u3000", "\u2009\u200A"})
  void testEmptyMetricCells(String cell) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> load("id\tdensity\tincome\na\t1\t" + cell + "\n"));
    assertEquals("line 2: empty value in column 3 (income)", error.getMessage());
  }

  /**
   * Identifiers are stripped by the Unicode White_Space property in every whitespace mode,
   * so U+001C (an information separator, whitespace only to the JDK) survives as an
   * identifier, and the loaded identifier remains usable after the active mode changes.
   *
   * @param mode The table whitespace mode.
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @ParameterizedTest
  @EnumSource(WhitespaceMode.class)
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testNeighborWhitespaceMode(WhitespaceMode mode) throws IOException {
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(mode);
      final String id = "\u001C";
      final PlaceProfiles profiles = load("id\tv\n" + id + "\t1\nordinary\t2\n");
      assertEquals(1.0, profiles.similarity(id, id));
      WhitespaceMode.setActive(mode == WhitespaceMode.LEGACY
          ? WhitespaceMode.UNICODE : WhitespaceMode.LEGACY);
      assertEquals(id, profiles.mostSimilar("ordinary", 1).getFirst().id());
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  /**
   * Cells are stripped by the Unicode White_Space property whatever the active
   * {@link WhitespaceMode}: U+0085 (next line) is not whitespace under the legacy
   * definition, but it is still padding around an identifier and still an empty cell.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testStripIgnoresTheWhitespaceMode() {
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      final InvalidFormatException duplicate = assertThrows(InvalidFormatException.class,
          () -> load("id\tvalue\na\t1\n\u0085a\u0085\t2\n"));
      assertEquals("line 3: duplicate id: a", duplicate.getMessage());
      final InvalidFormatException empty = assertThrows(InvalidFormatException.class,
          () -> load("id\tv\n\u0085\t1\n"));
      assertEquals("line 2: empty id", empty.getMessage());
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  /**
   * Rejects invalid UTF-8 even in comments instead of inserting replacement characters.
   *
   * @param table The table with a marker for malformed bytes.
   */
  @ParameterizedTest
  @ValueSource(strings = {"id\tv\na?\t1\nb\t2\n", "id\tv?\na\t1\nb\t2\n",
      "# ?\nid\tv\na\t1\nb\t2\n"})
  void testMalformedUtf8(String table) {
    final byte[] bytes = table.getBytes(StandardCharsets.UTF_8);
    bytes[table.indexOf('?')] = (byte) 0xC3;
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> PlaceProfiles.load(new ByteArrayInputStream(bytes)));
    assertEquals("profile table is not valid UTF-8", error.getMessage());
    assertInstanceOf(CharacterCodingException.class, error.getCause());
  }

  /**
   * Accepts the supported line endings and counts every physical line, comments included.
   *
   * @param ending The line separator.
   * @throws IOException Thrown if valid content cannot be loaded.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\n", "\r\n", "\r"})
  void testLineEndings(String ending) throws IOException {
    final String table = String.join(ending, "# note", "id\tv", "a\t1", "b\t2");
    assertEquals(-1.0, load(table).similarity("a", "b"));
    assertEquals("line 5: duplicate id: a", assertThrows(InvalidFormatException.class,
        () -> load(table + ending + "a\t3")).getMessage());
  }

  /**
   * Accepts CRLF line endings with comments and blank lines between data lines.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testCommentsAndBlankLinesBetweenCrlfDataLines() throws IOException {
    final PlaceProfiles profiles = load("id\tx\ty\r\n"
        + "# compass fixture with carriage returns and a comment\r\n"
        + "north\t1\t0\r\n"
        + "\r\n"
        + "south\t-1\t0\r\n"
        + "east\t0\t1\r\n"
        + "west\t0\t-1\r\n");
    assertEquals(List.of("x", "y"), profiles.metrics());
    assertFalse(profiles.contains("# compass fixture with carriage returns and a comment"));
    assertEquals(3, profiles.mostSimilar("north", 10).size());
    assertEquals(-1.0, profiles.similarity("north", "south"));
  }

  /**
   * Skips comments, indented by any Unicode whitespace, before the header and between data
   * lines.
   *
   * @param indent The whitespace before the comment marker.
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @ParameterizedTest
  @ValueSource(strings = {"", "   ", "\t", "\u3000", "\u2003"})
  void testIndentedComments(String indent) throws IOException {
    final PlaceProfiles profiles = load(indent + "# compass fixture\n\nid\tx\ty\nnorth\t1\t0\n"
        + indent + "# a note between data lines\nsouth\t-1\t0\n");
    assertEquals(List.of("x", "y"), profiles.metrics());
    assertTrue(profiles.contains("north"));
    assertTrue(profiles.contains("south"));
    assertEquals(-1.0, profiles.similarity("north", "south"));
  }

  /**
   * Keeps identifiers and metric names in any script exactly as written, including
   * supplementary characters and combining marks, so composed and decomposed spellings
   * are two places, and strips Unicode whitespace around values.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testIdentifiersAndMetricNamesInAnyScript() throws IOException {
    final String tokyo = "\u6771\u4EAC";
    final String athens = "\u0391\u03B8\u03AE\u03BD\u03B1";
    final String cairo = "\u0627\u0644\u0642\u0627\u0647\u0631\u0629";
    final String yoshino = "\uD842\uDFB7\u91CE";
    final String saoPauloComposed = "S\u00E3o Paulo";
    final String saoPauloDecomposed = "Sa\u0303o Paulo";
    final PlaceProfiles profiles = load("id\t\u4EBA\u53E3\u5BC6\u5EA6\t\u062F\u062E\u0644\n"
        + tokyo + "\t\u300038000\u3000\t95000\n"
        + athens + "\t36000\t110000\n"
        + cairo + "\t2000\t85000\n"
        + yoshino + "\t150\t45000\n"
        + saoPauloComposed + "\t12000\t60000\n"
        + saoPauloDecomposed + "\t12000\t60000\n");
    assertEquals(List.of("\u4EBA\u53E3\u5BC6\u5EA6", "\u062F\u062E\u0644"), profiles.metrics());
    for (final String id : List.of(tokyo, athens, cairo, yoshino, saoPauloComposed,
        saoPauloDecomposed)) {
      assertTrue(profiles.contains(id), id);
    }
    assertEquals(1.0, profiles.similarity(saoPauloComposed, saoPauloDecomposed));
    assertEquals(saoPauloDecomposed, profiles.mostSimilar(saoPauloComposed, 1).getFirst().id());
    assertEquals(athens, profiles.mostSimilar(tokyo, 1).getFirst().id());
  }

  /**
   * Strips surrounding whitespace from metric names, identifiers and values.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testCellsAreStripped() throws IOException {
    final PlaceProfiles profiles = load("id\t population \tarea \n"
        + "\u00A0north\u00A0\t\u00A01\t0\nsouth\t-1\t0\n");
    assertEquals(List.of("population", "area"), profiles.metrics());
    assertTrue(profiles.contains("north"));
    assertEquals(-1.0, profiles.similarity("north", "south"));
  }

  /**
   * Ignores a byte order mark at the start of the table, so an exported file whose first
   * line is a comment or the header loads like one without the mark.
   *
   * @param firstLine The first line of the table, before the mark is prepended.
   * @throws IOException Thrown if loading fails.
   */
  @ParameterizedTest
  @ValueSource(strings = {"# note\nid\tv", "id\tv"})
  void testLeadingByteOrderMarkIsIgnored(String firstLine) throws IOException {
    final PlaceProfiles profiles = load("\uFEFF" + firstLine + "\na\t1\nb\t2\n");
    assertEquals(List.of("v"), profiles.metrics());
    assertEquals(-1.0, profiles.similarity("a", "b"));
  }

  /**
   * Does not close the supplied stream, including after a format error.
   *
   * @param table Valid content or content with an empty metric cell.
   * @throws IOException Thrown if valid content cannot be loaded.
   */
  @ParameterizedTest
  @ValueSource(strings = {"id\tv\na\t1\nb\t2\n", "id\tv\na\t\n"})
  void testStreamRemainsOpen(String table) throws IOException {
    final CloseTrackingInputStream input = new CloseTrackingInputStream(table);
    if (table.contains("\t\n")) {
      assertThrows(InvalidFormatException.class, () -> PlaceProfiles.load(input));
    } else {
      PlaceProfiles.load(input);
    }
    assertFalse(input.closed);
  }

  /** Transport errors remain distinguishable from malformed content. */
  @Test
  void testTransportErrorIsPreserved() {
    final IOException failure = new IOException("read failed");
    final InputStream input = new InputStream() {
      /** {@inheritDoc} */
      @Override
      public int read() throws IOException {
        throw failure;
      }
    };
    assertSame(failure, assertThrows(IOException.class, () -> PlaceProfiles.load(input)));
  }

  /** Input stream that records whether the loader closed it. */
  private static final class CloseTrackingInputStream extends ByteArrayInputStream {
    private boolean closed;

    /**
     * Wraps UTF-8 table content.
     *
     * @param table The table text.
     */
    private CloseTrackingInputStream(String table) {
      super(table.getBytes(StandardCharsets.UTF_8));
    }

    /** {@inheritDoc} */
    @Override
    public void close() throws IOException {
      closed = true;
      super.close();
    }
  }
}
