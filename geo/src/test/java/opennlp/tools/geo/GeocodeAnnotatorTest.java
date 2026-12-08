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

package opennlp.tools.geo;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.geo.InMemoryGazetteer;
import opennlp.geo.PopulationPriorGeocoder;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnalyzer;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.util.Span;
import opennlp.tools.util.WhitespaceMode;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the {@link GeocodeAnnotator}: which entities become geocoder mentions, how the
 * geocoder's resolutions turn into the locations layer, and how that layer feeds the
 * region ballot downstream.
 */
public class GeocodeAnnotatorTest {

  /**
   * Builds an annotator that provides the entity layer with one {@code location} entity
   * per given name, spanning the name's first occurrence in the document text.
   *
   * @param names The entity surface forms; every name must occur in the text.
   * @return The entity-layer annotator. Never {@code null}.
   */
  private static DocumentAnnotator locationEntities(String... names) {
    return new DocumentAnnotator() {

      @Override
      public Document annotate(Document document) {
        final String text = document.text().toString();
        final List<Annotation<String>> entities = new ArrayList<>();
        for (final String name : names) {
          final int start = text.indexOf(name);
          if (start < 0) {
            throw new IllegalStateException("Fixture name not in the text: " + name);
          }
          entities.add(
              new Annotation<>(new Span(start, start + name.length()), "location"));
        }
        return document.with(Layers.ENTITIES, entities);
      }

      @Override
      public Set<LayerKey<?>> provides() {
        return Set.of(Layers.ENTITIES);
      }
    };
  }

  /**
   * Builds a city entry with alternate names, for a gazetteer behind a real geocoder.
   *
   * @param name The city name.
   * @param alternateNames The alternate names of the city.
   * @param countryCode The ISO 3166-1 alpha-2 country code.
   * @return The entry. Never {@code null}.
   */
  private static GazetteerEntry city(String name, List<String> alternateNames,
      String countryCode) {
    return new GazetteerEntry("test", name, name, alternateNames, new GeoPoint(0.0, 0.0),
        countryCode, List.of(), 1000, GazetteerEntry.FEATURE_CLASS_CITY, Map.of());
  }

  @Test
  void testUsageExamplePipelineFromEntitiesToRegionBallot() {
    // Two location entities go in; the geocoder knows Berlin and not Atlantis, so the
    // locations layer keeps exactly the one resolvable mention with its resolution, and
    // the region ballot downstream is built from that same layer.
    final Geocoder geocoder = GeoTestUtil.tableGeocoder(Map.of("Berlin", "DE"), 0.9);
    final String text = "flights from Berlin to Atlantis this week";

    final Document document = DocumentAnalyzer.builder()
        .add(locationEntities("Berlin", "Atlantis"))
        .add(new GeocodeAnnotator(geocoder))
        .add(new DocumentRegionAnnotator())
        .build()
        .analyze(text);

    final List<Annotation<GeoResolution>> locations =
        document.get(GeocodeAnnotator.LOCATIONS);
    assertEquals(1, locations.size());
    assertEquals(new Span(13, 19), locations.get(0).span());
    assertEquals("Berlin", locations.get(0).span().getCoveredText(text).toString());
    assertEquals("Berlin", locations.get(0).value().entry().name());
    assertEquals("DE", locations.get(0).value().entry().countryCode());
    assertEquals(0.9, locations.get(0).value().confidence(), 1e-9);

    final List<Annotation<RegionVote>> ballot =
        document.get(DocumentRegionAnnotator.REGIONS);
    assertEquals(1, ballot.size());
    assertEquals("DE", ballot.get(0).value().countryCode());
    assertEquals(1.0, ballot.get(0).value().share(), 1e-9);
    assertNull(ballot.get(0).span());
  }

  @Test
  void testCustomLocationTypesMatchCaseInsensitively() {
    // The set is configured mixed-case and the entities are typed upper- and
    // lower-case; every case combination of the same label qualifies.
    final Geocoder geocoder = GeoTestUtil.tableGeocoder(Map.of("Paris", "FR", "Lyon", "FR"), 0.7);
    final String text = "from Paris to Lyon";
    final Document input = Document.of(text).with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(5, 10), "PLACE"),
        new Annotation<>(new Span(14, 18), "place")));

    final List<Annotation<GeoResolution>> locations =
        new GeocodeAnnotator(geocoder, Set.of("Place")).annotate(input)
            .get(GeocodeAnnotator.LOCATIONS);
    assertEquals(2, locations.size());
    assertEquals(new Span(5, 10), locations.get(0).span());
    assertEquals("Paris", locations.get(0).value().entry().name());
    assertEquals(new Span(14, 18), locations.get(1).span());
    assertEquals("Lyon", locations.get(1).value().entry().name());
  }

  @Test
  void testEntityTypesOutsideTheConfiguredSetAreIgnored() {
    // Both entities carry non-location types, so the geocoder is never called and the
    // provided layer is empty.
    final String text = "Sydney Smith met the Berlin Philharmonic";
    final Document input = Document.of(text).with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(0, 12), "person"),
        new Annotation<>(new Span(21, 40), "organization")));

    final Document document = new GeocodeAnnotator(GeoTestUtil.unreachableGeocoder()).annotate(input);
    assertTrue(document.get(GeocodeAnnotator.LOCATIONS).isEmpty());
    assertTrue(document.layers().contains(GeocodeAnnotator.LOCATIONS));
  }

  @Test
  void testZeroEntitiesYieldAnEmptyLocationsLayer() {
    // A present-but-empty entity layer reads as zero entities; the locations layer is
    // still provided, just empty, and the geocoder is never called.
    final Document document = new GeocodeAnnotator(GeoTestUtil.unreachableGeocoder())
        .annotate(Document.of("no places").with(Layers.ENTITIES, List.of()));
    assertTrue(document.get(GeocodeAnnotator.LOCATIONS).isEmpty());
    assertTrue(document.layers().contains(GeocodeAnnotator.LOCATIONS));
  }

  /**
   * Verifies that a document without an entity layer is rejected with a message naming
   * the missing layer, matching the sibling region annotator: an absent required layer
   * is a pipeline error, not an entity-free document, so a missing entity stage cannot
   * silence every location of every document.
   */
  @Test
  void testAbsentEntityLayerThrowsWithExactMessage() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(GeoTestUtil.unreachableGeocoder()).annotate(Document.of("bare")));
    assertEquals("document lacks the required layer opennlp:entities<String>", e.getMessage());
  }

  /**
   * Verifies that mention membership is judged by character offsets, not by
   * {@link Span#equals(Object)}: entity spans carry their type, and a geocoder that
   * rebuilds its result spans without one still resolves the same stretch of text, so
   * its resolutions are accepted rather than rejected as foreign spans.
   */
  @Test
  void testUntypedResolutionSpanForTypedMentionIsAccepted() {
    final Geocoder untypedRebuilder = (text, mentions) -> {
      final List<GeoResolution> resolutions = new ArrayList<>();
      for (final Span mention : mentions) {
        resolutions.add(new GeoResolution(
            new Span(mention.getStart(), mention.getEnd()),
            GeoTestUtil.entry("sydney", "Sydney", "AU"), 0.8));
      }
      return resolutions;
    };
    final String text = "a Sydney landmark";
    final Document input = Document.of(text).with(Layers.ENTITIES,
        List.of(new Annotation<>(new Span(2, 8, "location"), "location")));

    final List<Annotation<GeoResolution>> locations = new GeocodeAnnotator(untypedRebuilder)
        .annotate(input).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(1, locations.size());
    assertEquals(2, locations.get(0).span().getStart());
    assertEquals(8, locations.get(0).span().getEnd());
    assertEquals("AU", locations.get(0).value().entry().countryCode());
  }

  /**
   * Verifies the production shape end to end: typed entity spans, as the name-finder
   * adapter emits them, pass through a geocoder that returns the given spans unchanged
   * and are matched back without loss.
   */
  @Test
  void testTypedMentionSpansRoundTripThroughTheMembershipCheck() {
    final Geocoder passThrough = (text, mentions) -> {
      final List<GeoResolution> resolutions = new ArrayList<>();
      for (final Span mention : mentions) {
        resolutions.add(new GeoResolution(mention, GeoTestUtil.entry("sydney", "Sydney", "AU"), 0.8));
      }
      return resolutions;
    };
    final String text = "a Sydney landmark";
    final Document input = Document.of(text).with(Layers.ENTITIES,
        List.of(new Annotation<>(new Span(2, 8, "location"), "location")));

    final List<Annotation<GeoResolution>> locations = new GeocodeAnnotator(passThrough)
        .annotate(input).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(1, locations.size());
    assertEquals(new Span(2, 8, "location"), locations.get(0).span());
  }

  /**
   * Verifies that a mention reaches the geocoder once however many entity annotations
   * cover its span: an ensemble of name finders may label {@code Sydney} both
   * {@code location} and {@code gpe}, and with both labels treated as locations the
   * geocoder still sees one mention, so the layer holds one row for it and a coherence
   * geocoder does not count it as its own context.
   */
  @Test
  void testMentionLabeledTwiceIsGeocodedOnce() {
    final List<String> seen = new ArrayList<>();
    final Geocoder recording = (text, mentions) -> {
      final List<GeoResolution> resolutions = new ArrayList<>();
      for (final Span mention : mentions) {
        seen.add(mention.getCoveredText(text).toString());
        resolutions.add(new GeoResolution(mention, GeoTestUtil.entry("Sydney", "AU"), 0.8));
      }
      return resolutions;
    };
    final String text = "Sydney and Auckland";
    final Span sydney = new Span(0, "Sydney".length());
    final Document input = Document.of(text).with(Layers.ENTITIES, List.of(
        new Annotation<>(sydney, GeoTestUtil.LOCATION),
        new Annotation<>(new Span(0, "Sydney".length(), "gpe"), "gpe"),
        new Annotation<>(new Span(text.indexOf("Auckland"), text.length()),
            GeoTestUtil.LOCATION)));

    final List<Annotation<GeoResolution>> locations =
        new GeocodeAnnotator(recording, Set.of(GeoTestUtil.LOCATION, "gpe"))
            .annotate(input).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(List.of("Sydney", "Auckland"), seen);
    assertEquals(2, locations.size());
    assertEquals(sydney, locations.get(0).span());
  }

  @Test
  void testMultipleResolutionsForOneMentionAreAllKept() {
    // A geocoder ranking two candidates for one mention yields two annotations on the
    // same span, in the geocoder's order, so the full ranked list stays available.
    final Geocoder geocoder = (text, mentions) -> {
      final List<GeoResolution> ranked = new ArrayList<>();
      for (final Span mention : mentions) {
        ranked.add(new GeoResolution(mention,
            GeoTestUtil.entry("springfield-us", "Springfield", "US"), 0.6));
        ranked.add(new GeoResolution(mention,
            GeoTestUtil.entry("springfield-ca", "Springfield", "CA"), 0.3));
      }
      return ranked;
    };
    final String text = "meet in Springfield today";
    final Document input = Document.of(text).with(Layers.ENTITIES,
        List.of(new Annotation<>(new Span(8, 19), "location")));

    final List<Annotation<GeoResolution>> locations =
        new GeocodeAnnotator(geocoder).annotate(input).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(2, locations.size());
    assertEquals(new Span(8, 19), locations.get(0).span());
    assertEquals(new Span(8, 19), locations.get(1).span());
    assertEquals("US", locations.get(0).value().entry().countryCode());
    assertEquals(0.6, locations.get(0).value().confidence(), 1e-9);
    assertEquals("CA", locations.get(1).value().entry().countryCode());
    assertEquals(0.3, locations.get(1).value().confidence(), 1e-9);
  }

  @Test
  void testGeocoderIoFailureSurfacesAsUncheckedIOException() {
    final Geocoder failing = (text, mentions) -> {
      throw new IOException("gazetteer offline");
    };
    final String text = "a Berlin landmark";
    final Document input = Document.of(text).with(Layers.ENTITIES,
        List.of(new Annotation<>(new Span(2, 8), "location")));

    final UncheckedIOException thrown = assertThrows(UncheckedIOException.class,
        () -> new GeocodeAnnotator(failing).annotate(input));
    assertEquals("geocoding failed", thrown.getMessage());
    assertEquals("gazetteer offline", thrown.getCause().getMessage());
  }

  /**
   * Verifies that a document already carrying the locations layer is rejected before the
   * geocoder is consulted, so a pipeline that runs the stage twice costs no gazetteer or
   * service call.
   */
  @Test
  void testPresentLocationsLayerIsRejectedBeforeGeocoding() {
    final Document located = GeoTestUtil.withLocationEntities("a dispatch from Bilbao", "Bilbao")
        .with(GeocodeAnnotator.LOCATIONS, List.of());
    final GeocodeAnnotator annotator = new GeocodeAnnotator(GeoTestUtil.unreachableGeocoder());

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> annotator.annotate(located));
    assertEquals("layer is already present: opennlp:locations<GeoResolution>", e.getMessage());
  }

  @Test
  void testResolutionOutsideTheGivenMentionsIsRejected() {
    // The Geocoder contract binds every returned mention() to one of the input spans.
    // A geocoder that trims the span it was handed breaks that contract, and the layer
    // it would produce could no longer be matched back to its entity, so the violation
    // is reported instead of being carried into the layer.
    final Geocoder trimming = (text, mentions) -> {
      final List<GeoResolution> resolutions = new ArrayList<>();
      for (final Span mention : mentions) {
        resolutions.add(new GeoResolution(
            new Span(mention.getStart(), mention.getEnd() - 1),
            GeoTestUtil.entry("Sydney", "AU"), 0.8));
      }
      return resolutions;
    };
    final String text = "a Sydney landmark";
    final Document input = Document.of(text).with(Layers.ENTITIES,
        List.of(new Annotation<>(new Span(2, 8), "location")));

    final IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(trimming).annotate(input));
    assertTrue(thrown.getMessage().contains("mention"), thrown.getMessage());
  }

  /**
   * A gazetteer listing {@code C} for C\u00F3rdoba and {@code S} for S\u00E3o Paulo as
   * alternate names turns a tagger's stray single-letter location into a large city.
   * Excluding single ASCII letters keeps the real names and drops the letters before the
   * geocoder sees them; by default every mention is still passed on.
   */
  @Test
  void testSingleAsciiLettersCanBeExcluded() {
    final Geocoder geocoder = new PopulationPriorGeocoder(InMemoryGazetteer.fromEntries(List.of(
        city("Dublin", List.of(), "IE"),
        city("Sao Paulo", List.of("S"), "BR"),
        city("Cordoba", List.of("C"), "AR"))));
    final String text = "Dublin c C S Sao Paulo Cordoba";
    final Document input = Document.of(text).with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(0, 6), "location"),
        new Annotation<>(new Span(7, 8), "location"),
        new Annotation<>(new Span(9, 10), "location"),
        new Annotation<>(new Span(11, 12), "location"),
        new Annotation<>(new Span(13, 22), "location"),
        new Annotation<>(new Span(23, 30), "location")));

    final List<Annotation<GeoResolution>> all = new GeocodeAnnotator(geocoder)
        .annotate(input).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(List.of("Dublin", "c", "C", "S", "Sao Paulo", "Cordoba"), all.stream()
        .map(a -> a.span().getCoveredText(text).toString()).distinct().toList());

    final List<Annotation<GeoResolution>> names = new GeocodeAnnotator(geocoder,
        Set.of("location"), GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS)
        .annotate(input).get(GeocodeAnnotator.LOCATIONS);
    assertEquals(List.of("Dublin", "Sao Paulo", "Cordoba"), names.stream()
        .map(a -> a.span().getCoveredText(text).toString()).distinct().toList());
  }

  /**
   * Verifies that a single letter whose compatibility form is an ASCII letter is excluded
   * too, because the gazetteers fold names by NFKC and match it like the ASCII letter: a
   * fullwidth {@code \uFF23} in Japanese text, a mathematical bold {@code S} outside the
   * Basic Multilingual Plane, and a double-struck {@code C} resolve to the large cities
   * by default and reach no geocoder under the policy.
   *
   * @param letter The single compatibility letter of the mention.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\uFF23", "\uFF53", "\uD835\uDC12", "\u2102"})
  void testCompatibilityFormsOfSingleAsciiLettersAreExcluded(String letter) {
    final Geocoder geocoder = new PopulationPriorGeocoder(InMemoryGazetteer.fromEntries(List.of(
        city("Sao Paulo", List.of("S"), "BR"),
        city("Cordoba", List.of("C"), "AR"))));
    final Document input = GeoTestUtil.withLocationEntities("\u5E02\u5834 " + letter, letter);

    assertEquals(1, new GeocodeAnnotator(geocoder).annotate(input)
        .get(GeocodeAnnotator.LOCATIONS).size());
    assertTrue(new GeocodeAnnotator(geocoder, Set.of(GeoTestUtil.LOCATION),
        GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS)
        .annotate(input).get(GeocodeAnnotator.LOCATIONS).isEmpty());
  }

  /**
   * Only a mention of exactly one ASCII letter is excluded: an accented or CJK letter, a
   * two-letter abbreviation, and a letter with a combining mark reach the geocoder.
   */
  @Test
  void testOnlySingleAsciiLettersAreExcluded() {
    final List<String> seen = new ArrayList<>();
    final Geocoder recording = (text, mentions) -> {
      for (final Span mention : mentions) {
        seen.add(mention.getCoveredText(text).toString());
      }
      return List.of();
    };
    final String text = "s \u00C5 \u6771 St S\u00E3o Paulo c\u0301";
    final List<Annotation<String>> entities = new ArrayList<>();
    int start = 0;
    for (int i = 0; i <= text.length(); i++) {
      if (i == text.length() || text.charAt(i) == ' ') {
        entities.add(new Annotation<>(new Span(start, i), "location"));
        start = i + 1;
      }
    }
    new GeocodeAnnotator(recording, Set.of("location"),
        GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS)
        .annotate(Document.of(text).with(Layers.ENTITIES, entities));
    assertEquals(List.of("\u00C5", "\u6771", "St", "S\u00E3o", "Paulo", "c\u0301"), seen);
  }

  /**
   * A document whose only location mentions are excluded gets an empty layer without a
   * geocoder call.
   */
  @Test
  void testExcludingEveryMentionSkipsTheGeocoder() {
    final Geocoder failing = (text, mentions) -> {
      throw new AssertionError("the geocoder must not be called");
    };
    final Document input = Document.of("a b").with(Layers.ENTITIES, List.of(
        new Annotation<>(new Span(0, 1), "location"),
        new Annotation<>(new Span(2, 3), "location")));
    assertTrue(new GeocodeAnnotator(failing, Set.of("location"),
        GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS)
        .annotate(input).get(GeocodeAnnotator.LOCATIONS).isEmpty());
  }

  @Test
  void testMentionPolicyValidation() {
    final Geocoder geocoder = GeoTestUtil.tableGeocoder(Map.of(), 0.5);
    assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(geocoder, Set.of("location"), null));
  }

  @Test
  void testTypeSetValidation() {
    final Geocoder geocoder = GeoTestUtil.tableGeocoder(Map.of(), 0.5);
    assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(geocoder, null));
    assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(geocoder, Set.of(" ")));
    assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(geocoder, Collections.singleton(null)));
    // U+00A0, the no-break space: blank under the project whitespace definition even
    // though the JDK's own blank check does not cover it
    assertThrows(IllegalArgumentException.class,
        () -> new GeocodeAnnotator(geocoder, Set.of("\u00A0")));
  }

  /**
   * The location type blank checks of both annotators follow the Unicode White_Space
   * property whatever the active {@link WhitespaceMode}: U+0085 (next line) is not
   * whitespace under the legacy definition, but a type made of it is still blank.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testBlankTypeChecksIgnoreTheWhitespaceMode() {
    final Geocoder geocoder = GeoTestUtil.tableGeocoder(Map.of(), 0.5);
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      assertThrows(IllegalArgumentException.class,
          () -> new GeocodeAnnotator(geocoder, Set.of("\u0085")));
      assertThrows(IllegalArgumentException.class,
          () -> new DocumentRegionAnnotator(Set.of("\u0085")));
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }
}
