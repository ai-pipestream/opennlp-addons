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
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.geo.GeoPoint;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests {@link Gazetteer#lookupFuzzy(CharSequence, FuzzyMetric, double, int)}: the exact-only
 * default, the near-miss search of the index-backed gazetteers, and the overlay.
 */
class GazetteerFuzzyLookupTest {

  /**
   * Builds a test place.
   *
   * @param id The record id.
   * @param name The canonical name.
   * @param alternates The alternate names.
   * @param population The population.
   * @return The entry.
   */
  static GazetteerEntry place(String id, String name, List<String> alternates, long population) {
    return new GazetteerEntry("test", id, name, alternates, new GeoPoint(10.0, 20.0), "US",
        List.of(), population, GazetteerEntry.FEATURE_CLASS_CITY, Map.of());
  }

  /** Two Springfields, one listed under an alternate name that is also near the query. */
  private static InMemoryGazetteer springfields() {
    return InMemoryGazetteer.fromEntries(List.of(
        place("il", "Springfield", List.of("Springfeld"), 114_394),
        place("mo", "Springfield", List.of(), 169_176),
        place("chi", "Chicago", List.of(), 2_746_388)));
  }

  /**
   * {@return gazetteers whose lookup is index-backed or an overlay over such a gazetteer}
   */
  static Stream<Gazetteer> searchingGazetteers() {
    final InMemoryGazetteer base = springfields();
    return Stream.of(base, new OverlayGazetteer(base, InMemoryGazetteer.fromEntries(List.of()),
        List.of()));
  }

  /**
   * Verifies that a typo finds every record of the near names once, at the similarity of
   * its closest name, each below 1 and at or above the threshold. {@code Springfeld}, the
   * alternate name of the Illinois record, is closer to {@code Springfeild} than
   * {@code Springfield} is, so Illinois ranks first despite its smaller population.
   *
   * @param gazetteer The gazetteer under test.
   */
  @ParameterizedTest
  @MethodSource("searchingGazetteers")
  void testTypoFindsEveryRecordOnce(Gazetteer gazetteer) throws IOException {
    final List<GazetteerMatch> hits =
        gazetteer.lookupFuzzy("Springfeild", FuzzyMetric.COMBINED, 0.8, 10);
    assertEquals(List.of("il", "mo"), hits.stream().map(h -> h.entry().recordId()).toList());
    for (final GazetteerMatch hit : hits) {
      assertTrue(hit.similarity() >= 0.8 && hit.similarity() < 1.0, hit.toString());
    }
    assertEquals(FuzzyMetric.COMBINED.similarity("springfeild", "springfeld"),
        hits.get(0).similarity());
    assertEquals(FuzzyMetric.COMBINED.similarity("springfeild", "springfield"),
        hits.get(1).similarity());
  }

  /**
   * {@return every searching gazetteer with an exact query, a capitalized one and one with
   * an accent the folding removes}
   */
  static Stream<Arguments> exactQueries() {
    return searchingGazetteers().flatMap(gazetteer -> Stream.of("Springfield", "SPRINGFIELD",
        "Springfíeld").map(query -> Arguments.of(gazetteer, query)));
  }

  /**
   * Verifies that an exact name scores 1, and that the query is folded like the names.
   *
   * @param gazetteer The gazetteer under test.
   * @param query     A query that folds to the name.
   */
  @ParameterizedTest
  @MethodSource("exactQueries")
  void testExactAndFoldedNamesScoreOne(Gazetteer gazetteer, String query) throws IOException {
    final List<GazetteerMatch> hits = gazetteer.lookupFuzzy(query, FuzzyMetric.COMBINED, 1.0, 10);
    assertEquals(List.of("mo", "il"), hits.stream().map(h -> h.entry().recordId()).toList());
    assertEquals(1.0, hits.get(0).similarity());
  }

  /**
   * Verifies that the limit caps the result, also at a threshold of 0, and that a query
   * without a word finds nothing.
   *
   * @param gazetteer The gazetteer under test.
   */
  @ParameterizedTest
  @MethodSource("searchingGazetteers")
  void testLimitAndEmptyQuery(Gazetteer gazetteer) throws IOException {
    assertEquals(2, gazetteer.lookupFuzzy("Springfield", FuzzyMetric.COMBINED, 0.0, 2).size());
    assertEquals(1, gazetteer.lookupFuzzy("Springfield", FuzzyMetric.COMBINED, 0.0, 1).size());
    assertEquals(List.of(), gazetteer.lookupFuzzy(" -- ", FuzzyMetric.COMBINED, 0.0, 5));
  }

  /**
   * {@return every metric with query and name pairs of different lengths, some of which
   * score exactly the length bound}
   */
  static Stream<Arguments> thresholdPairs() {
    return Stream.of(FuzzyMetric.values()).flatMap(metric -> Stream.of(
        Arguments.of(metric, "a", "aaa"), Arguments.of(metric, "ab", "abcdef"),
        Arguments.of(metric, "par", "paris"), Arguments.of(metric, "lon", "london")));
  }

  /**
   * Verifies that a match scoring exactly the threshold is kept: the length window the
   * search prunes with never cuts a name the metric would admit.
   *
   * @param metric The metric under test.
   * @param query  The query.
   * @param name   The only name of the gazetteer.
   */
  @ParameterizedTest
  @MethodSource("thresholdPairs")
  void testThresholdEqualMatchIsKept(FuzzyMetric metric, String query, String name)
      throws IOException {
    final InMemoryGazetteer gazetteer =
        InMemoryGazetteer.fromEntries(List.of(place("1", name, List.of(), 1_000)));
    final double exact = metric.similarity(query, name);
    final List<GazetteerMatch> hits = gazetteer.lookupFuzzy(query, metric, exact, 5);
    assertEquals(1, hits.size());
    assertEquals(exact, hits.get(0).similarity());
  }

  /**
   * Verifies that records tied at the limit's similarity are chosen by the population
   * prior, not by the order the names were found in.
   */
  @Test
  void testTieAtTheLimitGoesToThePrior() throws IOException {
    final InMemoryGazetteer gazetteer = InMemoryGazetteer.fromEntries(List.of(
        place("small", "Parid", List.of(), 10), place("large", "Parix", List.of(), 1_000)));
    final List<GazetteerMatch> hits =
        gazetteer.lookupFuzzy("Paris", FuzzyMetric.NORMALIZED_LEVENSHTEIN, 0.8, 1);
    assertEquals(1, hits.size());
    assertEquals("large", hits.get(0).entry().recordId());
  }

  /** Places named in other scripts, one of them with a combining vowel sign. */
  private static final InMemoryGazetteer OTHER_SCRIPTS = InMemoryGazetteer.fromEntries(List.of(
      place("moscow", "Москва", List.of(), 12_600_000),
      place("athens", "Αθήνα", List.of(), 640_000),
      place("cairo", "القاهرة", List.of(), 10_000_000),
      place("delhi", "दिल्ली", List.of(), 16_800_000),
      place("yoshino", "吉野町", List.of(), 6_000)));

  /**
   * Verifies that names of other scripts are compared by folded code points: Greek
   * accents and case fold away, a combining vowel sign is one code point, and a
   * supplementary ideograph is one code point, not two UTF-16 units. Japanese names fold to
   * one word per ideograph, so the key of 吉野町 is {@code 吉 野 町}, five code points with
   * the separators, and the variant 𠮷 for 吉 is one substitution in five.
   *
   * @param query      The misspelled or variant query.
   * @param recordId   The record it finds.
   * @param similarity The normalized Levenshtein similarity of the folded names.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "Масква;moscow;0.8333333333333334",
      "ΑΘΗΝΑ;athens;1.0",
      "Αθινα;athens;0.8",
      "القاهره;cairo;0.8571428571428572",
      "देल्ली;delhi;0.8333333333333334",
      "𠮷野町;yoshino;0.8"
  })
  void testOtherScriptsCompareFoldedCodePoints(String query, String recordId,
      double similarity) throws IOException {
    final List<GazetteerMatch> hits =
        OTHER_SCRIPTS.lookupFuzzy(query, FuzzyMetric.NORMALIZED_LEVENSHTEIN, 0.8, 5);
    assertEquals(List.of(recordId), hits.stream().map(h -> h.entry().recordId()).toList());
    assertEquals(similarity, hits.get(0).similarity(), 1e-12);
  }

  /**
   * Verifies the bundled table: a misspelled London still reaches London, England first.
   */
  @Test
  void testBundledGazetteerFindsAMisspelledCity() throws IOException {
    final List<GazetteerMatch> hits = BundledGazetteer.getInstance()
        .lookupFuzzy("Londn", FuzzyMetric.COMBINED, 0.8, 5);
    assertEquals("London", hits.get(0).entry().name());
    assertEquals("GB", hits.get(0).entry().countryCode());
  }

  /**
   * Verifies the default of a gazetteer without a near-miss search: exact matches only,
   * each scoring 1, capped by the limit.
   */
  @Test
  void testDefaultFindsExactMatchesOnly() throws IOException {
    final Gazetteer plain = new CountingGazetteer(springfields());
    assertEquals(List.of(), plain.lookupFuzzy("Springfeild", FuzzyMetric.COMBINED, 0.8, 10));
    final List<GazetteerMatch> exact =
        plain.lookupFuzzy("Springfield", FuzzyMetric.COMBINED, 0.8, 10);
    assertEquals(List.of("mo", "il"), exact.stream().map(h -> h.entry().recordId()).toList());
    assertTrue(exact.stream().allMatch(h -> h.similarity() == 1.0));
    assertEquals(1, plain.lookupFuzzy("Springfield", FuzzyMetric.COMBINED, 0.8, 1).size());
  }

  /**
   * Verifies that the overlay drops a suppressed base record and keeps an added one, as
   * its exact lookup does.
   */
  @Test
  void testOverlayAppliesSuppressionsAndAdditions() throws IOException {
    final InMemoryGazetteer additions = InMemoryGazetteer.fromEntries(
        List.of(place("ma", "Springfield", List.of(), 155_929)));
    final OverlayGazetteer overlay = new OverlayGazetteer(springfields(), additions,
        List.of(new Suppression("Springfield", "US", null)));
    final List<GazetteerMatch> hits =
        overlay.lookupFuzzy("Springfeild", FuzzyMetric.COMBINED, 0.8, 10);
    assertEquals(List.of("ma"), hits.stream().map(h -> h.entry().recordId()).toList());
  }

  /**
   * Verifies that a base record replaced by an addition with the same (source, record id)
   * stays hidden from the fuzzy lookup, also when the addition carries another name that
   * the query does not reach.
   */
  @Test
  void testOverlayHidesARecordReplacedUnderAnotherName() throws IOException {
    final InMemoryGazetteer additions = InMemoryGazetteer.fromEntries(
        List.of(place("il", "Springfield Township", List.of(), 114_394)));
    final OverlayGazetteer overlay = new OverlayGazetteer(springfields(), additions, List.of());
    final List<GazetteerMatch> hits =
        overlay.lookupFuzzy("Springfeild", FuzzyMetric.COMBINED, 0.8, 10);
    assertEquals(List.of("mo"), hits.stream().map(h -> h.entry().recordId()).toList());
  }

  /**
   * {@return a gazetteer with the default search and an index-backed one}
   */
  static Stream<Gazetteer> everyGazetteer() {
    return Stream.concat(searchingGazetteers(), Stream.of(new CountingGazetteer(springfields())));
  }

  /**
   * {@return every gazetteer with each rejected fuzzy lookup argument and its message}
   */
  static Stream<Arguments> rejectedArguments() {
    return everyGazetteer().flatMap(gazetteer -> Stream.of(
        Arguments.of(gazetteer, null, FuzzyMetric.COMBINED, 0.8, 1, "name must not be null"),
        Arguments.of(gazetteer, "a", null, 0.8, 1, "metric must not be null"),
        Arguments.of(gazetteer, "a", FuzzyMetric.COMBINED, Double.NaN, 1,
            "minSimilarity must be in [0, 1], got: NaN"),
        Arguments.of(gazetteer, "a", FuzzyMetric.COMBINED, -0.1, 1,
            "minSimilarity must be in [0, 1], got: -0.1"),
        Arguments.of(gazetteer, "a", FuzzyMetric.COMBINED, 1.1, 1,
            "minSimilarity must be in [0, 1], got: 1.1"),
        Arguments.of(gazetteer, "a", FuzzyMetric.COMBINED, Double.POSITIVE_INFINITY, 1,
            "minSimilarity must be in [0, 1], got: Infinity"),
        Arguments.of(gazetteer, "a", FuzzyMetric.COMBINED, 0.8, 0, "limit must be positive")));
  }

  /**
   * Verifies the argument checks of every implementation.
   *
   * @param gazetteer     The gazetteer under test.
   * @param name          The query.
   * @param metric        The metric.
   * @param minSimilarity The threshold.
   * @param limit         The limit.
   * @param message       The exception message.
   */
  @ParameterizedTest
  @MethodSource("rejectedArguments")
  void testArgumentValidation(Gazetteer gazetteer, String name, FuzzyMetric metric,
      double minSimilarity, int limit, String message) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> gazetteer.lookupFuzzy(name, metric, minSimilarity, limit));
    assertEquals(message, e.getMessage());
  }
}
