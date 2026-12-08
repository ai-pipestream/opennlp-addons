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

import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests that spatial coherence moves an ambiguous mention toward the document's other
 * mentions, while lone mentions keep the population prior.
 */
public class SpatialCoherenceGeocoderTest {

  private static GazetteerEntry place(String id, String name, double lat, double lon,
      String country, long population) {
    return new GazetteerEntry("test", id, name, List.of(), new GeoPoint(lat, lon),
        country, List.of(), population, GazetteerEntry.FEATURE_CLASS_CITY, Map.of());
  }

  private static final Gazetteer GAZETTEER = InMemoryGazetteer.fromEntries(List.of(
      place("paris-fr", "Paris", 48.85, 2.35, "FR", 2_100_000),
      place("paris-tx", "Paris", 33.66, -95.56, "US", 25_000),
      place("dallas", "Dallas", 32.78, -96.80, "US", 1_300_000),
      place("houston", "Houston", 29.76, -95.36, "US", 2_300_000),
      place("london", "London", 51.51, -0.13, "GB", 8_800_000)));

  private final SpatialCoherenceGeocoder geocoder = new SpatialCoherenceGeocoder(GAZETTEER);

  private static List<Span> mentionsOf(String text, String... names) {
    return Arrays.stream(names)
        .map(name -> new Span(text.indexOf(name), text.indexOf(name) + name.length()))
        .toList();
  }

  @Test
  void testContextMovesParisToTexas() throws IOException {
    final String text = "the tour hits Dallas, Paris and Houston";
    final List<GeoResolution> resolutions =
        geocoder.resolve(text, mentionsOf(text, "Dallas", "Paris", "Houston"));
    assertEquals(3, resolutions.size());
    assertEquals("paris-tx", resolutions.get(1).entry().recordId());
    assertTrue(resolutions.get(1).confidence() > 0.5);
  }

  @Test
  void testLoneParisKeepsThePopulationPrior() throws IOException {
    final String text = "a week in Paris";
    final List<GeoResolution> resolutions =
        geocoder.resolve(text, mentionsOf(text, "Paris"));
    assertEquals(1, resolutions.size());
    assertEquals("paris-fr", resolutions.get(0).entry().recordId());
  }

  @Test
  void testEuropeanContextKeepsParisInFrance() throws IOException {
    final String text = "flights between London and Paris";
    final List<GeoResolution> resolutions =
        geocoder.resolve(text, mentionsOf(text, "London", "Paris"));
    assertEquals("paris-fr", resolutions.get(1).entry().recordId());
  }

  @Test
  void testUnresolvedMentionsAreOmitted() throws IOException {
    final String text = "Dallas and Atlantis";
    final List<GeoResolution> resolutions =
        geocoder.resolve(text, mentionsOf(text, "Dallas", "Atlantis"));
    assertEquals(1, resolutions.size());
    assertEquals("dallas", resolutions.get(0).entry().recordId());
    assertEquals(0.9d, resolutions.get(0).confidence());
  }

  @Test
  void testValidation() {
    assertThrows(IllegalArgumentException.class, () -> new SpatialCoherenceGeocoder(null));
    assertThrows(IllegalArgumentException.class, () -> geocoder.resolve(null, List.of()));
    assertThrows(IllegalArgumentException.class, () -> geocoder.resolve("x", null));
    assertThrows(IllegalArgumentException.class,
        () -> geocoder.resolve("x", List.of(new Span(0, 5))));
  }

  @Test
  void testAntipodalContextProducesAFiniteDistance() throws IOException {
    final GeoPoint ambiguousPoint = new GeoPoint(-61.23628525861706, -132.98189410882517);
    final Gazetteer antipodalGazetteer = InMemoryGazetteer.fromEntries(List.of(
        place("first", "Choice", ambiguousPoint.latitude(), ambiguousPoint.longitude(), "US", 2),
        place("second", "Choice", ambiguousPoint.latitude(), ambiguousPoint.longitude(), "US", 1),
        place("context", "Context", 61.2362852585404, 47.01810589109053, "AU", 1)));
    final SpatialCoherenceGeocoder antipodal = new SpatialCoherenceGeocoder(antipodalGazetteer);
    final String text = "Choice Context";

    final List<GeoResolution> resolutions =
        antipodal.resolve(text, mentionsOf(text, "Choice", "Context"));

    assertEquals("first", resolutions.get(0).entry().recordId());
  }

  /** Candidates at the very point of the context carry no separating evidence. */
  @Test
  void testCandidatesAtTheContextPointKeepThePriorAtBaseConfidence() throws IOException {
    final Gazetteer colocated = InMemoryGazetteer.fromEntries(List.of(
        place("first", "Choice", 10.0, 20.0, "US", 2),
        place("second", "Choice", 10.0, 20.0, "US", 1),
        place("context", "Context", 10.0, 20.0, "US", 1)));
    final String text = "Choice Context";

    final List<GeoResolution> resolutions = new SpatialCoherenceGeocoder(colocated)
        .resolve(text, mentionsOf(text, "Choice", "Context"));

    assertEquals("first", resolutions.get(0).entry().recordId(), "the prior breaks the tie");
    assertEquals(0.5d, resolutions.get(0).confidence());
  }

  /**
   * Mentions of the same name are no evidence for each other: repeating {@code Paris} three
   * times next to Dallas and Houston resolves every one of them like a single mention would.
   */
  @Test
  void testRepeatingANameDoesNotOutvoteItsContext() throws IOException {
    final String text = "Paris and Dallas, Paris and Houston, Paris again.";
    final List<Span> mentions = List.of(new Span(0, 5), new Span(10, 16), new Span(18, 23),
        new Span(28, 35), new Span(37, 42));

    final List<GeoResolution> resolutions = geocoder.resolve(text, mentions);

    assertEquals(List.of("paris-tx", "dallas", "paris-tx", "houston", "paris-tx"),
        resolutions.stream().map(resolution -> resolution.entry().recordId()).toList());
  }

  /** A document repeating one mention asks the gazetteer for that name once. */
  @Test
  void testRepeatedMentionsAreLookedUpOnce() throws IOException {
    final CountingGazetteer counting = new CountingGazetteer(GAZETTEER);
    final String text = "Paris and Dallas, Paris and Houston, Paris again.";
    final List<Span> mentions = List.of(new Span(0, 5), new Span(10, 16), new Span(18, 23),
        new Span(28, 35), new Span(37, 42));

    final List<GeoResolution> resolutions =
        new SpatialCoherenceGeocoder(counting).resolve(text, mentions);

    assertEquals(5, resolutions.size());
    assertEquals(3, counting.lookups(), "one lookup per distinct mention text");
  }
}
