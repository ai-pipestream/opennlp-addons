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
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.geo.AttributeValue;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoBoundingBox;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the gazetteer examples of the {@code geo.xml} manual chapter as printed there: the
 * bundled gazetteer, in-memory gazetteers, name matching, place records, and table errors.
 */
public class GazetteerUsageExampleTest {

  /**
   * The bundled table answers accented queries, serves a representative per country and finds
   * no place by a country's code.
   */
  @Test
  void testBundledGazetteer() throws IOException {
    final Gazetteer gazetteer = BundledGazetteer.getInstance();

    final GazetteerEntry zurich = gazetteer.lookup("Zürich").get(0);
    assertEquals("Zurich", zurich.name());
    assertEquals("CH", zurich.countryCode());
    assertEquals("Q72", zurich.attributes().get(GazetteerEntry.ATTRIBUTE_KEY_WIKIDATA).value());

    final String largest = gazetteer.byRegion("jp").orElseThrow().name();
    assertEquals("Tokyo", largest);

    assertEquals(List.of(), gazetteer.lookup("USA"));
    assertEquals("GN", gazetteer.lookup("Mali").get(0).countryCode());
  }

  /** Caller-supplied entries are indexed by every name and served like a loaded table. */
  @Test
  void testInMemoryGazetteer() throws IOException {
    final GazetteerEntry depot = new GazetteerEntry("fleet", "depot-7", "Nordhafen Depot",
        List.of("Depot 7"), new GeoPoint(53.54, 9.98), "DE", List.of("Hamburg"), 0L,
        GazetteerEntry.FEATURE_CLASS_POI, Map.of());
    final Gazetteer gazetteer = InMemoryGazetteer.fromEntries(List.of(depot));

    assertEquals(List.of(depot), gazetteer.lookup("DEPOT 7"));
    assertEquals(Optional.of(depot), gazetteer.byId("fleet", "depot-7"));
    assertEquals(Optional.of(depot), gazetteer.byRegion("de"));
    assertEquals(Set.of("fleet"), gazetteer.sources());
  }

  /** Names match across case, accents, apostrophes and line breaks, but only whole. */
  @Test
  void testNameMatching() throws IOException {
    final GazetteerEntry ivoryCoast = new GazetteerEntry("atlas", "ci", "Côte d'Ivoire",
        List.of(), new GeoPoint(7.54, -5.55), "CI", List.of(), 0L,
        GazetteerEntry.FEATURE_CLASS_ADMIN, Map.of());
    final GazetteerEntry giessen = new GazetteerEntry("atlas", "gi", "Gießen",
        List.of(), new GeoPoint(50.58, 8.68), "DE", List.of(), 0L,
        GazetteerEntry.FEATURE_CLASS_CITY, Map.of());
    final Gazetteer gazetteer = InMemoryGazetteer.fromEntries(List.of(ivoryCoast, giessen));

    assertEquals(List.of(ivoryCoast), gazetteer.lookup("COTE D’IVOIRE"));
    assertEquals(List.of(ivoryCoast), gazetteer.lookup("Côte\nd'Ivoire"));
    assertEquals(List.of(giessen), gazetteer.lookup("GIESSEN"));
    assertEquals(List.of(), gazetteer.lookup("Cote"));
  }

  /** Records validate their values, and a box can cross the antimeridian. */
  @Test
  void testPlaceRecords() {
    final GeoBoundingBox fiji = new GeoBoundingBox(177.0, -21.0, -178.0, -12.0);
    final GazetteerEntry suva = new GazetteerEntry("atlas", "suva", "Suva", List.of(),
        new GeoPoint(-18.13302, 178.44171), fiji, "FJ", List.of("Central"), 175399L,
        GazetteerEntry.FEATURE_CLASS_CITY,
        Map.of(GazetteerEntry.ATTRIBUTE_KEY_WIKIDATA, new AttributeValue("Q38807", "atlas", "")));

    assertTrue(fiji.contains(suva.location()));
    assertTrue(fiji.contains(new GeoPoint(-17.8, -179.0)));
    assertFalse(fiji.contains(new GeoPoint(-17.8, 0.0)));
    assertEquals(new GeoPoint(-16.5, 179.5), fiji.center());

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> new GeoPoint(91.0, 0.0));
    assertEquals("latitude must be in [-90, 90], got: 91.0", e.getMessage());
  }

  /** A byte order mark, comments and blank lines are skipped; a bad row reports its line. */
  @Test
  void testReadingTables() {
    final String table = "﻿# id\tname\talternates\tlat\tlon\tcc\n"
        + "hq\tHead Office\t\t52.52\t13.40\tDE\n"
        + "\n"
        + "lab\tResearch Lab\t\t52,51\t13.38\tDE\n";
    final InputStream in = new ByteArrayInputStream(table.getBytes(StandardCharsets.UTF_8));

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> UserGazetteer.load(in, "sites"));
    assertEquals("line 4 is not a gazetteer row: For input string: \"52,51\"", e.getMessage());
  }

  /** Without the bad row the same table loads, its byte order mark skipped. */
  @Test
  void testReadingTablesWithoutTheBadRow() throws IOException {
    final String table = "﻿# id\tname\talternates\tlat\tlon\tcc\n"
        + "hq\tHead Office\t\t52.52\t13.40\tDE\n";
    final Gazetteer gazetteer = UserGazetteer.load(
        new ByteArrayInputStream(table.getBytes(StandardCharsets.UTF_8)), "sites");

    assertEquals("hq", gazetteer.lookup("Head Office").get(0).recordId());
  }
}
