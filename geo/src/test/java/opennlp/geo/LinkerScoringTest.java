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
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the context scorers behind {@link GeoEntityLinker}: Geohash cells, country
 * evidence, and region evidence.
 */
class LinkerScoringTest {

  private static final double EPSILON = 1e-9;

  /**
   * Verifies Geohash encoding against published reference cells.
   */
  @ParameterizedTest
  @CsvSource({
      "57.64911, 10.40744, 11, u4pruydqqvj",
      "42.6, -5.6, 5, ezs42",
      "51.507, -0.128, 6, gcpvj0",
      "51.48, 0.005, 6, u10hb5",
      "-90, -180, 3, 000",
      "90, 180, 3, zzz"
  })
  void testGeohashEncoding(double lat, double lon, int precision, String hash) {
    assertEquals(hash, Geohash.encode(new GeoPoint(lat, lon), precision));
  }

  /**
   * Verifies that decoding yields the centre of the cell and that the shared prefix of
   * two cells is counted.
   */
  @Test
  void testGeohashDecoding() {
    final GeoPoint centre = Geohash.decode("ezs42");
    assertEquals(42.60498046875, centre.latitude(), EPSILON);
    assertEquals(-5.60302734375, centre.longitude(), EPSILON);
    assertEquals(3, Geohash.sharedPrefixLength("dp0ab", "dp0zz"));
    assertEquals(0, Geohash.sharedPrefixLength("gcpvj0", "u10hb5"));
  }

  /**
   * Verifies that decoding rejects what the encoder never writes.
   *
   * @param hash    The malformed cell.
   * @param message The exception message.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "'';hash must not be empty",
      "ezs4a;hash has a character outside the Geohash alphabet: ezs4a",
      "EZS42;hash has a character outside the Geohash alphabet: EZS42",
      "ezs4é;hash has a character outside the Geohash alphabet: ezs4é"
  })
  void testGeohashDecodingRejectsForeignCells(String hash, String message) {
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> Geohash.decode(hash));
    assertEquals(message, e.getMessage());
  }

  /**
   * {@return a candidate at a point, found with similarity 1}
   *
   * @param id  The record id.
   * @param lat The latitude.
   * @param lon The longitude.
   */
  private GazetteerMatch at(String id, double lat, double lon) {
    return new GazetteerMatch(
        GeoEntityLinkerTest.place(id, id, lat, lon, "US", List.of(), 1_000), 1.0);
  }

  /**
   * Verifies that the Illinois Springfield, inside the cluster of Decatur and Chicago,
   * outscores the Missouri one.
   */
  @Test
  void testGeohashFavorsTheCluster() {
    final double[][] scores = new GeohashScorer(5).scores(List.of(
        List.of(at("il", 39.7817, -89.6501), at("mo", 37.2153, -93.2982)),
        List.of(at("decatur", 39.8403, -88.9548)),
        List.of(at("chicago", 41.8500, -87.6500))), new int[] {0, 1, 2});
    assertTrue(scores[0][0] > scores[0][1], scores[0][0] + " <= " + scores[0][1]);
  }

  /**
   * Verifies that distance support crosses a cell border: London and Greenwich share no
   * Geohash prefix across the prime meridian but lie 9 km apart; Sydney gives no support,
   * and a lone mention scores the middle.
   */
  @Test
  void testGeohashDistanceCrossesThePrimeMeridian() {
    final GeohashScorer scorer = new GeohashScorer(6);
    final GazetteerMatch london = at("london", 51.507, -0.128);
    final int[] twoNames = {0, 1};
    assertTrue(scorer.scores(List.of(List.of(london), List.of(at("greenwich", 51.48, 0.005))),
        twoNames)[0][0] > 0.95);
    assertTrue(scorer.scores(List.of(List.of(london), List.of(at("sydney", -33.8688, 151.2093))),
        twoNames)[0][0] < 0.05);
    assertEquals(0.5, scorer.scores(List.of(List.of(london)), new int[] {0})[0][0]);
  }

  /**
   * Verifies the mentions that give no spatial support: one with the same name, one with
   * the same several candidates under another name, as a misspelling has, and one without
   * candidates.
   */
  @Test
  void testGeohashSkipsRepeatedNamesAndCandidateLists() {
    final List<GazetteerMatch> springfields =
        List.of(at("il", 39.7817, -89.6501), at("mo", 37.2153, -93.2982));
    final double[][] scores = new GeohashScorer(4).scores(
        List.of(springfields, springfields, springfields, List.of()), new int[] {0, 0, 1, 2});
    for (final double[] mention : List.of(scores[0], scores[1], scores[2])) {
      assertArrayEquals(new double[] {0.5, 0.5}, mention);
    }
    assertArrayEquals(new double[] {}, scores[3]);
  }

  /**
   * {@return texts with the codes of their country signals, left to right: names of one to
   * several words, longest first, with any case, width, accents and apostrophe, before a
   * possessive or a hyphen, across a line break, and flags of assigned codes; subdivision
   * flags, lone regional indicators and aliases name no country}
   */
  static Stream<Arguments> countrySignals() {
    return Stream.of(
        Arguments.of("the United States' position", List.of("US")),
        Arguments.of("the Philippines' coast", List.of("PH")),
        Arguments.of("they said 'France' was", List.of("FR")),
        Arguments.of("France's coast and Spain\u2019s king", List.of("FR", "ES")),
        Arguments.of("the France-based firm", List.of("FR")),
        Arguments.of("\uFF26\uFF32\uFF21\uFF2E\uFF23\uFF25 in fullwidth letters", List.of("FR")),
        Arguments.of("Springfield in the United\nStates.", List.of("US")),
        Arguments.of("Abidjan, C\u00f4te d\u2019Ivoire's capital", List.of("CI")),
        Arguments.of("Sarajevo, Bosnia & Herzegovina", List.of("BA")),
        Arguments.of("Bissau, Guinea-Bissau", List.of("GW")),
        Arguments.of("Port Moresby, Papua New Guinea", List.of("PG")),
        Arguments.of("\uD83C\uDDEB\uD83C\uDDF7 Lyon", List.of("FR")),
        Arguments.of("Lyon\uD83C\uDDEB\uD83C\uDDF7\uD83C\uDDE9\uD83C\uDDEA",
            List.of("FR", "DE")),
        Arguments.of("\uD83C\uDDFD\uD83C\uDDFD unassigned", List.of()),
        Arguments.of("\uD83C\uDFF4\uDB40\uDC67\uDB40\uDC62\uDB40\uDC73\uDB40\uDC63\uDB40\uDC74"
            + "\uDB40\uDC7F Glasgow", List.of()),
        Arguments.of("\uD83C\uDDEB alone", List.of()),
        Arguments.of("Springfield, Illinois", List.of()),
        Arguments.of("the USA and the UK", List.of()));
  }

  /**
   * Verifies the country names and flags found in a text.
   *
   * @param text     The text.
   * @param expected The codes of its signals, left to right.
   */
  @ParameterizedTest
  @MethodSource("countrySignals")
  void testCountrySignals(String text, List<String> expected) {
    assertEquals(expected, codes(new CountryProximity(250), text));
  }

  /**
   * {@return the country codes of a text's signals, in order}
   *
   * @param country The scorer.
   * @param text The text.
   */
  private static List<String> codes(CountryProximity country, String text) {
    return country.textSignals(new DocumentWords(text, List.of())).stream()
        .map(CountryProximity.Signal::country).toList();
  }

  /**
   * Verifies country scores: matching evidence lifts, contrary evidence lowers, and
   * evidence overlapping the mention, as {@code Panama} inside {@code Panama City}, is
   * ignored.
   */
  @Test
  void testCountryScores() {
    final CountryProximity country = new CountryProximity(250);
    final DocumentWords words =
        new DocumentWords("We drove from Paris, Texas in the United States.", List.of());
    final Span paris = new Span(14, 19);
    final List<CountryProximity.Signal> signals = country.textSignals(words);
    assertTrue(country.score(paris, List.of(paris), "US", signals, words) > 0.9);
    assertTrue(country.score(paris, List.of(paris), "FR", signals, words) < 0.1);
    assertEquals(0.5, country.score(paris, List.of(paris), null, signals, words));

    final DocumentWords panama = new DocumentWords("Panama City, Florida", List.of());
    final List<CountryProximity.Signal> overlapping = country.textSignals(panama);
    assertEquals(List.of("PA"),
        overlapping.stream().map(CountryProximity.Signal::country).toList());
    final Span panamaCity = new Span(0, 11);
    assertEquals(0.5,
        country.score(panamaCity, List.of(panamaCity), "US", overlapping, panama));
    assertEquals(0.5,
        country.score(panamaCity, List.of(panamaCity), "PA", overlapping, panama));
  }

  /**
   * Verifies region scores: a region name next to the mention lifts the score, one far
   * away lifts it less, and one overlapping the mention is ignored.
   */
  @Test
  void testRegionScoresDecayWithDistance() {
    final ProvinceProximity province = new ProvinceProximity(250);
    final List<String> illinois = List.of("illinois");
    final Span springfield = new Span(0, 11);
    final List<Span> alone = List.of(springfield);
    final double near = province.score(springfield, alone, illinois, List.of(),
        new DocumentWords("Springfield, Illinois", List.of()));
    final double far = province.score(springfield, alone, illinois, List.of(),
        new DocumentWords("Springfield " + "x ".repeat(5_000) + "Illinois", List.of()));
    assertTrue(near > 0.95, "near " + near);
    assertTrue(far > 0.5 && far < 0.6, "far " + far);
    final Span newYork = new Span(7, 15);
    assertEquals(0.5, province.score(newYork, List.of(newYork), List.of("new york"), List.of(),
        new DocumentWords("I love New York.", List.of())));
    assertEquals(0.5, province.score(springfield, alone, List.of(), List.of(),
        new DocumentWords("Springfield, Illinois", List.of())));
  }

  /**
   * Verifies where a region name occurs in a text: across other punctuation, case and
   * accents, with an apostrophe inside a word, with the English possessive, in scripts
   * written without spaces and with combining marks, but never as part of a longer word.
   *
   * @param text     The text.
   * @param region   The region name as a gazetteer lists it.
   * @param expected The covered text of each occurrence, separated by {@code |}, or empty.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "Paris, Île de France;Ile-de-France;Île de France",
      "Paris, ÎLE-DE-FRANCE;Ile-de-France;ÎLE-DE-FRANCE",
      "Aosta, Valle d’Aosta;Valle d'Aosta;Valle d’Aosta",
      "Austin is Texas's capital and Texas’ largest;Texas;Texas's|Texas",
      "St. John's, Newfoundland;St. John's;St. John's",
      "府中市は東京都にある;東京都;東京都",
      "ไปกรุงเทพมหานครเมื่อวาน;กรุงเทพมหานคร;กรุงเทพมหานคร",
      "वह नई दिल्ली में है;नई दिल्ली;नई दिल्ली",
      "Москва, Московская область;Московская область;Московская область",
      "Texasville and New Yorkers;Texas;",
      "Texasville and New Yorkers;New York;"
  })
  void testRegionOccurrences(String text, String region, String expected) {
    final List<String> found = new DocumentWords(text, List.of())
        .occurrences(GazetteerIndex.foldKey(region)).stream()
        .map(span -> span.getCoveredText(text).toString()).toList();
    assertEquals(expected == null ? List.of() : List.of(StringUtil.split(expected, '|')), found);
  }

  /**
   * Verifies that a name inside a longer location mention is part of that mention's name:
   * {@code Mexico} in {@code New Mexico} is neither a region occurrence nor a country
   * signal, while a mention that is the whole name, and the name outside any mention, are.
   */
  @Test
  void testNamesInsideALongerMentionAreLeftOut() {
    final String text = "Santa Fe, New Mexico, is far from Mexico City and from Mexico.";
    final List<Span> mentions = List.of(new Span(0, 8), new Span(10, 20), new Span(34, 45),
        new Span(55, 61));
    assertEquals("New Mexico", mentions.get(1).getCoveredText(text).toString());
    assertEquals("Mexico City", mentions.get(2).getCoveredText(text).toString());
    assertEquals("Mexico", mentions.get(3).getCoveredText(text).toString());
    final DocumentWords words = new DocumentWords(text, mentions);
    assertEquals(List.of(new Span(55, 61)), words.occurrences("mexico"));
    assertEquals(List.of(new Span(55, 61)), new CountryProximity(250).textSignals(words).stream()
        .map(CountryProximity.Signal::span).toList());
    assertEquals(3, new DocumentWords(text, List.of()).occurrences("mexico").size());
  }

  /**
   * Verifies that the region evidence of other mentions' candidates counts by weight and
   * distance, that a non-matching signal pulls the score down, and that a signal at a
   * mention that repeats the scored mention is ignored.
   */
  @Test
  void testRegionSignalsFromOtherMentions() {
    final ProvinceProximity province = new ProvinceProximity(250);
    final DocumentWords words = new DocumentWords("Springfield near Decatur", List.of());
    final Span springfield = new Span(0, 11);
    final Span decatur = new Span(17, 24);
    final List<String> containment = List.of("illinois");
    final List<ProvinceProximity.Signal> illinois =
        List.of(new ProvinceProximity.Signal(decatur, "illinois", 0.5));
    final List<ProvinceProximity.Signal> missouri =
        List.of(new ProvinceProximity.Signal(decatur, "missouri", 0.5));
    final List<Span> alone = List.of(springfield);
    assertTrue(province.score(springfield, alone, containment, illinois, words) > 0.5);
    assertTrue(province.score(springfield, alone, containment, missouri, words) < 0.5);
    assertEquals(0.5, province.score(springfield, List.of(springfield, decatur), containment,
        illinois, words));
  }
}
