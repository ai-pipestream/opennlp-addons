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

package opennlp.geo;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the GeoNames main-format loader against a small project-authored fixture; the
 * rows are synthetic and carry no data from the publisher.
 */
public class GeoNamesGazetteerTest {

  private static String row(String id, String name, String ascii, String alternates,
      String lat, String lon, String featureClass, String country, String population) {
    return String.join("\t", id, name, ascii, alternates, lat, lon, featureClass,
        "XXX", country, "", "", "", "", "", population, "", "", "Etc/UTC", "2026-01-01");
  }

  private static final String FIXTURE = String.join("\n",
      row("1", "M\u00fcnchen", "Munchen", "Munich,Monaco di Baviera", "48.14", "11.58",
          "P", "DE", "1500000"),
      row("2", "Paris", "Paris", "Lutetia", "48.85", "2.35", "P", "FR", "2100000"),
      row("3", "Paris", "Paris", "", "33.66", "-95.56", "P", "US", "25000"),
      row("4", "Texas", "Texas", "", "31.25", "-99.25", "A", "US", "29000000"),
      "") + "\n";

  private static GeoNamesGazetteer gazetteer() throws IOException {
    return GeoNamesGazetteer.load(
        new ByteArrayInputStream(FIXTURE.getBytes(StandardCharsets.UTF_8)));
  }

  /**
   * Pins the cookbook path documented in {@code geo.xml}: load a user-downloaded
   * GeoNames extract by path and get candidates ranked by population descending.
   */
  @Test
  void testLoadsFromAFile(@TempDir Path dir) throws IOException {
    final Path table = dir.resolve("cities500.txt");
    Files.writeString(table, FIXTURE, StandardCharsets.UTF_8);

    final GeoNamesGazetteer gazetteer = GeoNamesGazetteer.load(table);
    final List<GazetteerEntry> candidates = gazetteer.lookup("Paris");
    assertEquals("FR", candidates.get(0).countryCode()); // the most populous Paris ranks first
  }

  @Test
  void testLookupMatchesCanonicalAsciiAndAlternateNames() throws IOException {
    final GeoNamesGazetteer gazetteer = gazetteer();
    assertEquals("1", gazetteer.lookup("M\u00fcnchen").get(0).recordId());
    assertEquals("1", gazetteer.lookup("munchen").get(0).recordId());
    assertEquals("1", gazetteer.lookup("MUNICH").get(0).recordId());
    assertEquals("1", gazetteer.lookup("Monaco di Baviera").get(0).recordId());
    assertTrue(gazetteer.lookup("Springfield").isEmpty());
  }

  @Test
  void testCandidatesAreRankedByPopulation() throws IOException {
    final List<GazetteerEntry> candidates = gazetteer().lookup("Paris");
    assertEquals(2, candidates.size());
    assertEquals("FR", candidates.get(0).countryCode());
    assertEquals("US", candidates.get(1).countryCode());
  }

  @Test
  void testFeatureClassMapping() throws IOException {
    assertEquals(GazetteerEntry.FEATURE_CLASS_CITY,
        gazetteer().lookup("Paris").get(0).featureClass());
    assertEquals(GazetteerEntry.FEATURE_CLASS_ADMIN,
        gazetteer().lookup("Texas").get(0).featureClass());
  }

  @Test
  void testByIdAndByRegionAndSources() throws IOException {
    final GeoNamesGazetteer gazetteer = gazetteer();
    assertEquals("Paris", gazetteer.byId(GeoNamesGazetteer.SOURCE, "2").get().name());
    assertTrue(gazetteer.byId("elsewhere", "2").isEmpty());
    // the most populous entry represents the region
    assertEquals("Texas", gazetteer.byRegion("us").get().name());
    assertEquals(Set.of(GeoNamesGazetteer.SOURCE), gazetteer.sources());
  }

  /**
   * Verifies that a byte order mark at the start of the table does not become part of the
   * first record id, which would make that record unreachable by {@code byId}.
   */
  @Test
  void testLeadingByteOrderMarkIsIgnored() throws IOException {
    final GeoNamesGazetteer gazetteer = GeoNamesGazetteer.load(
        new ByteArrayInputStream(("\uFEFF" + FIXTURE).getBytes(StandardCharsets.UTF_8)));
    assertEquals("M\u00fcnchen", gazetteer.byId(GeoNamesGazetteer.SOURCE, "1").orElseThrow().name());
    assertEquals(4, gazetteer.lookup("Paris").size() + gazetteer.lookup("Texas").size()
        + gazetteer.lookup("Munich").size());
  }

  @Test
  void testByRegionUnknownCodeReturnsEmpty() throws IOException {
    // well-formed but absent from the fixture
    assertTrue(gazetteer().byRegion("XX").isEmpty());
  }

  /** The ASCII name column holds one name, so a comma in it does not split it. */
  @Test
  void testAsciiNameWithACommaStaysOneAlternate() throws IOException {
    final GeoNamesGazetteer gazetteer = GeoNamesGazetteer.load(new ByteArrayInputStream(
        (row("3688689", "Bogot\u00e1, D.C.", "Bogota, D.C.", "Santa Fe de Bogota", "4.61",
            "-74.08", "P", "CO", "7674366") + "\n").getBytes(StandardCharsets.UTF_8)));

    final GazetteerEntry bogota = gazetteer.byId(GeoNamesGazetteer.SOURCE, "3688689").orElseThrow();

    assertEquals(List.of("Bogota, D.C.", "Santa Fe de Bogota"), bogota.alternateNames());
    assertEquals(bogota, gazetteer.lookup("Bogota D.C.").get(0));
  }

  @ParameterizedTest
  @MethodSource("malformedContent")
  void testRejectsMalformedContentNamingTheLine(String content, String message) {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> GeoNamesGazetteer.load(new ByteArrayInputStream(content.getBytes(StandardCharsets.UTF_8))));
    assertEquals(message, e.getMessage());
  }

  @Test
  void testRejectsExtraColumns() {
    final String content = row("5", "Nowhere", "Nowhere", "", "1", "2", "P", "DE", "1")
        + "\textra\n";
    assertThrows(InvalidFormatException.class, () -> GeoNamesGazetteer.load(
        new ByteArrayInputStream(content.getBytes(StandardCharsets.UTF_8))));
  }

  @Test
  void testRejectsDuplicateRecordIds() {
    final String content = row("5", "First", "First", "", "1", "2", "P", "DE", "1")
        + "\n" + row("5", "Second", "Second", "", "3", "4", "P", "DE", "1") + "\n";
    assertThrows(InvalidFormatException.class, () -> GeoNamesGazetteer.load(
        new ByteArrayInputStream(content.getBytes(StandardCharsets.UTF_8))));
  }

  @Test
  void testRejectsMalformedUtf8() {
    final byte[] content = (row("5", "Nowhere", "Nowhere", "", "1", "2", "P", "DE", "1")
        + "\n").getBytes(StandardCharsets.UTF_8);
    content[2] = (byte) 0xc3;

    assertThrows(IOException.class,
        () -> GeoNamesGazetteer.load(new ByteArrayInputStream(content)));
  }

  private static Stream<Arguments> malformedContent() {
    return Stream.of(
        Arguments.of("too\tfew\tcolumns\n", "line 1 has 3 columns, expected 19"),
        Arguments.of(row("1", "Somewhere", "Somewhere", "", "1", "2", "P", "DE", "1") + "\n"
                + row("5", "Nowhere", "Nowhere", "", "not-a-lat", "0", "P", "DE", "1") + "\n",
            "line 2 is not a GeoNames row: For input string: \"not-a-lat\""),
        Arguments.of(row("5", "Nowhere", "Nowhere", "", "91", "0", "P", "DE", "1") + "\n",
            "line 1 is not a GeoNames row: latitude must be in [-90, 90], got: 91.0"),
        Arguments.of(row("5", "Nowhere", "Nowhere", "", "1", "2", "P", "de", "1") + "\n",
            "line 1 is not a GeoNames row: countryCode must be an ISO 3166-1 alpha-2 code"
                + " (two ASCII capital letters) or null, got: de"),
        Arguments.of("", "the table contains no rows"));
  }

  /**
   * Verifies that cell padding is trimmed by Unicode whitespace, not only ASCII, so a name
   * padded with a no-break or ideographic space is still found by its plain spelling.
   */
  @Test
  void testTrimsUnicodeWhitespacePadding() throws IOException {
    final GeoNamesGazetteer gazetteer = GeoNamesGazetteer.load(new ByteArrayInputStream(
        (row("7", " Lyon　", "Lyon", " Lugdunum ", "45.76", "4.84", "P",
            "FR ", " 500000") + "\n").getBytes(StandardCharsets.UTF_8)));
    final List<GazetteerEntry> found = gazetteer.lookup("Lyon");
    assertEquals(1, found.size());
    assertEquals("Lyon", found.get(0).name());
    assertEquals("FR", found.get(0).countryCode());
    assertEquals(500000L, found.get(0).population());
    assertEquals("7", gazetteer.lookup("Lugdunum").get(0).recordId());
  }
}
