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
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.geo.GeocodeAnnotator;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the geocoding annotator listings of the {@code geo.xml} manual chapter: the
 * location entities of a document are geocoded against the bundled gazetteer into the
 * locations layer, and the single-letter mention policy keeps a stray letter away from a
 * gazetteer that lists it as an abbreviation.
 */
public class GeocodeAnnotatorUsageExampleTest {

  /** The example document: two capitals and a place no gazetteer knows. */
  private static final String TEXT =
      "The ferry from Helsinki reached Tallinn before noon; the brochure also named Atlantis.";

  /**
   * Builds the example document, whose entity layer a name finder would provide.
   *
   * @return The document with its three location entities. Never {@code null}.
   */
  private Document exampleDocument() {
    return Document.of(TEXT).with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(15, 23), "location"),   // Helsinki
        new Annotation<>(new Span(32, 39), "location"),   // Tallinn
        new Annotation<>(new Span(77, 85), "location"))); // Atlantis
  }

  @Test
  void testExampleSpansCoverTheMentions() {
    assertEquals("Helsinki", TEXT.substring(15, 23));
    assertEquals("Tallinn", TEXT.substring(32, 39));
    assertEquals("Atlantis", TEXT.substring(77, 85));
  }

  /**
   * Helsinki and Tallinn each have one candidate in the bundled table and resolve at the
   * single-candidate confidence of 0.9; Atlantis resolves to nothing and has no row.
   */
  @Test
  void testLocationsLayer() {
    final Gazetteer gazetteer = BundledGazetteer.getInstance();
    final Document located =
        new GeocodeAnnotator(new PopulationPriorGeocoder(gazetteer)).annotate(exampleDocument());
    final List<Annotation<GeoResolution>> locations = located.get(GeocodeAnnotator.LOCATIONS);

    assertEquals(2, locations.size());
    final GeoResolution helsinki = locations.get(0).value();
    assertEquals(new Span(15, 23), locations.get(0).span());
    assertEquals("FI", helsinki.entry().countryCode());
    assertEquals(new GeoPoint(60.1638, 24.93246), helsinki.entry().location());
    assertEquals(0.9, helsinki.confidence(), 0.0);
    final GeoResolution tallinn = locations.get(1).value();
    assertEquals(new Span(32, 39), locations.get(1).span());
    assertEquals("EE", tallinn.entry().countryCode());
    assertEquals(0.9, tallinn.confidence(), 0.0);
  }

  /**
   * A customer table lists {@code S} for São Paulo. By default a stray {@code S} from
   * the tagger resolves to the city; under the single-letter policy it never reaches the
   * geocoder, and the real name still resolves.
   */
  @Test
  void testSingleLetterPolicy() {
    final Gazetteer gazetteer = InMemoryGazetteer.fromEntries(List.of(
        new GazetteerEntry("crm", "sp", "Sao Paulo", List.of("S"), new GeoPoint(-23.55, -46.63),
            "BR", List.of(), 12_300_000L, GazetteerEntry.FEATURE_CLASS_CITY, Map.of())));
    final String text = "Warehouse S restocked the Sao Paulo branch.";
    final Document document = Document.of(text).with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(10, 11), "location"),   // S, tagged by mistake
        new Annotation<>(new Span(26, 35), "location"))); // Sao Paulo

    final GeocodeAnnotator everything = new GeocodeAnnotator(new PopulationPriorGeocoder(gazetteer));
    final GeocodeAnnotator names = new GeocodeAnnotator(new PopulationPriorGeocoder(gazetteer),
        Set.of("location"), GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS);

    assertEquals(2, everything.annotate(document).get(GeocodeAnnotator.LOCATIONS).size());
    final List<Annotation<GeoResolution>> locations =
        names.annotate(document).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(1, locations.size());
    assertEquals("Sao Paulo", locations.get(0).span().getCoveredText(text).toString());
    assertEquals("BR", locations.get(0).value().entry().countryCode());
  }
}
