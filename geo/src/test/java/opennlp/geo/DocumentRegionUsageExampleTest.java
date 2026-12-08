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

import java.util.List;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.geo.DocumentRegionAnnotator;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.geo.GeocodeAnnotator;
import opennlp.tools.geo.RegionVote;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * Checks the region ballot listings of the {@code geo.xml} manual chapter: a document's
 * location entities are geocoded into the locations layer, become a ballot of
 * countries, and the winner is elected with a margin.
 */
public class DocumentRegionUsageExampleTest {

  /** The example document: a US state that is also a country name, a city, a country. */
  private static final String TEXT =
      "Georgia's governor met growers in Atlanta before flying to Mexico.";

  /**
   * Annotates the example document as the manual does.
   *
   * @return The ballot of the example document. Never {@code null}.
   */
  private List<Annotation<RegionVote>> exampleBallot() {
    final Gazetteer gazetteer = InMemoryGazetteer.fromEntries(List.of(
        new GazetteerEntry("crm", "ga", "Georgia", List.of(), new GeoPoint(32.65, -83.44),
            "US", List.of(), 10_700_000L, GazetteerEntry.FEATURE_CLASS_ADMIN, Map.of()),
        new GazetteerEntry("crm", "atl", "Atlanta", List.of(), new GeoPoint(33.75, -84.39),
            "US", List.of("Georgia"), 499_000L, GazetteerEntry.FEATURE_CLASS_CITY, Map.of())));
    final Document document = Document.of(TEXT).with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(0, 7), "location"),     // Georgia
        new Annotation<>(new Span(34, 41), "location"),   // Atlanta
        new Annotation<>(new Span(59, 65), "location"))); // Mexico

    final Document located =
        new GeocodeAnnotator(new PopulationPriorGeocoder(gazetteer)).annotate(document);
    final Document regions = new DocumentRegionAnnotator().annotate(located);
    return regions.get(DocumentRegionAnnotator.REGIONS);
  }

  @Test
  void testExampleSpansCoverTheMentions() {
    assertEquals("Georgia", TEXT.substring(0, 7));
    assertEquals("Atlanta", TEXT.substring(34, 41));
    assertEquals("Mexico", TEXT.substring(59, 65));
  }

  /**
   * The geocoder resolves Georgia and Atlanta to the United States at 0.9 each, so the
   * name table is not asked whether Georgia is a country; Mexico is no gazetteer entry
   * but names a country, worth 0.95.
   */
  @Test
  void testBallot() {
    final List<Annotation<RegionVote>> ballot = exampleBallot();

    assertEquals(2, ballot.size());
    assertEquals("US", ballot.get(0).value().countryCode());
    assertEquals(1.8 / 2.75, ballot.get(0).value().share(), 1e-9);
    assertEquals("MX", ballot.get(1).value().countryCode());
    assertEquals(0.95 / 2.75, ballot.get(1).value().share(), 1e-9);
    assertNull(ballot.get(0).span());
  }

  /**
   * A flag of Qatar, the regional indicator pair U+1F1F6 U+1F1E6, votes for its country
   * without any entity or geocoder row.
   */
  @Test
  void testFlagVotes() {
    final Document flagged = Document.of("Kickoff tonight \uD83C\uDDF6\uD83C\uDDE6")
        .with(Layers.ENTITIES, List.of())
        .with(GeocodeAnnotator.LOCATIONS, List.of());

    final List<Annotation<RegionVote>> ballot =
        new DocumentRegionAnnotator().annotate(flagged).get(DocumentRegionAnnotator.REGIONS);
    assertEquals(1, ballot.size());
    assertEquals("QA", ballot.get(0).value().countryCode());
    assertEquals(1.0, ballot.get(0).value().share(), 0.0);
  }

  /** The United States lead by about 0.31: decisive at 0.25, not at 0.4. */
  @Test
  void testWinner() {
    final List<Annotation<RegionVote>> ballot = exampleBallot();

    assertEquals(Optional.of("US"),
        DocumentRegionAnnotator.winner(ballot, 0.25).map(RegionVote::countryCode));
    assertEquals(Optional.empty(), DocumentRegionAnnotator.winner(ballot, 0.4));
  }
}
