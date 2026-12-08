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
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.geo.GeocodeAnnotator;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests {@link GeoEntityLinker}: the combined ranking picks the place the document's other
 * mentions, country names, and region names point to, where a population prior alone
 * picks the larger namesake.
 */
class GeoEntityLinkerTest {

  /**
   * Builds a test place.
   *
   * @param id The record id.
   * @param name The canonical name.
   * @param lat The latitude.
   * @param lon The longitude.
   * @param country The country code.
   * @param containment The enclosing regions, outermost first.
   * @param population The population.
   * @return The entry.
   */
  static GazetteerEntry place(String id, String name, double lat, double lon,
      String country, List<String> containment, long population) {
    return new GazetteerEntry("geonames", id, name, List.of(), new GeoPoint(lat, lon), country,
        containment, population, GazetteerEntry.FEATURE_CLASS_CITY, Map.of());
  }

  /** Two Springfields and two Parises, with neighbors of one of each. */
  private static final InMemoryGazetteer GAZETTEER = InMemoryGazetteer.fromEntries(List.of(
      place("4250542", "Springfield", 39.7817, -89.6501, "US",
          List.of("Illinois", "Sangamon County"), 114_394),
      place("4409896", "Springfield", 37.2153, -93.2982, "US",
          List.of("Missouri", "Greene County"), 169_176),
      place("4887398", "Chicago", 41.8500, -87.6500, "US", List.of("Illinois"), 2_746_388),
      place("4236835", "Decatur", 39.8403, -88.9548, "US", List.of("Illinois"), 70_522),
      place("2988507", "Paris", 48.8534, 2.3488, "FR", List.of("Ile-de-France"), 2_138_551),
      place("4717560", "Paris", 33.6609, -95.5555, "US", List.of("Texas", "Lamar County"),
          24_476),
      place("2996944", "Lyon", 45.7485, 4.8467, "FR", List.of("Auvergne-Rhone-Alpes"),
          522_250)));

  /**
   * Finds the span of the first occurrence of a word.
   *
   * @param text The text.
   * @param needle The word.
   * @return The span of the word in the text.
   */
  private static Span mentionOf(String text, String needle) {
    final int start = text.indexOf(needle);
    assertTrue(start >= 0, needle);
    return new Span(start, start + needle.length());
  }

  /**
   * Finds the spans of several words.
   *
   * @param text The text.
   * @param needles The words.
   * @return Their spans, in the order given.
   */
  private static List<Span> mentionsOf(String text, String... needles) {
    final List<Span> spans = new ArrayList<>();
    for (final String needle : needles) {
      spans.add(mentionOf(text, needle));
    }
    return spans;
  }

  /**
   * Verifies that Decatur, Chicago, and the word Illinois move Springfield to Illinois,
   * although the population prior picks the larger Springfield, Missouri.
   */
  @Test
  void testContextPicksTheSmallerSpringfield() throws IOException {
    final String text = "Officials met in Springfield, Illinois after stops in Decatur and Chicago.";
    final List<Span> mentions = mentionsOf(text, "Springfield", "Decatur", "Chicago");
    assertEquals("4409896", new PopulationPriorGeocoder(GAZETTEER).resolve(text, mentions)
        .get(0).entry().recordId());

    final GeoEntityLinker linker = GeoEntityLinker.builder(GAZETTEER).maxCandidates(3).build();
    final List<GeoResolution> resolved = linker.resolve(text, mentions);
    assertEquals(List.of("4250542", "4236835", "4887398"),
        resolved.stream().map(r -> r.entry().recordId()).toList());
    assertEquals(mentions, resolved.stream().map(GeoResolution::mention).toList());

    final List<LinkedCandidate> springfield = linker.link(text, mentions).get(0);
    assertEquals(List.of("4250542", "4409896"),
        springfield.stream().map(c -> c.entry().recordId()).toList());
    assertTrue(springfield.get(0).score() > springfield.get(1).score());
    assertTrue(springfield.get(0).geohashScore() > springfield.get(1).geohashScore());
    assertTrue(springfield.get(0).provinceScore() > springfield.get(1).provinceScore());
    assertEquals(springfield.get(0).score(), resolved.get(0).confidence());
  }

  /**
   * Verifies that a misspelled mention is still linked, with a fuzzy score below 1.
   */
  @Test
  void testMisspelledMentionIsLinked() throws IOException {
    final String text = "Springfeild in Illinois near Chicago";
    final List<Span> mentions = mentionsOf(text, "Springfeild", "Chicago");
    final List<List<LinkedCandidate>> linked = new GeoEntityLinker(GAZETTEER).link(text, mentions);
    final LinkedCandidate best = linked.get(0).get(0);
    assertEquals("4250542", best.entry().recordId());
    assertTrue(best.fuzzyScore() >= 0.8 && best.fuzzyScore() < 1.0, best.toString());
  }

  /**
   * Verifies that the country name and flag in the text, with the state name next to the
   * mention, move Paris to Texas.
   */
  @Test
  void testCountryAndRegionNamesPickParisTexas() throws IOException {
    final String text = "We drove from Paris, Texas in the United States 🇺🇸.";
    final List<Span> mentions = List.of(mentionOf(text, "Paris"));
    final List<LinkedCandidate> paris = new GeoEntityLinker(GAZETTEER).link(text, mentions).get(0);
    assertEquals("4717560", paris.get(0).entry().recordId());
    final LinkedCandidate france = paris.get(1);
    assertTrue(paris.get(0).countryScore() > france.countryScore());
    assertTrue(paris.get(0).provinceScore() > france.provinceScore());
    assertTrue(paris.get(0).populationScore() < france.populationScore());
  }

  /** Orange in Vaucluse and the larger Orange in California. */
  private static final InMemoryGazetteer ORANGES = InMemoryGazetteer.fromEntries(List.of(
      place("2989317", "Orange", 44.1381, 4.8075, "FR",
          List.of("Provence-Alpes-Côte d'Azur", "Vaucluse"), 28_500),
      place("5379513", "Orange", 33.7879, -117.8531, "US",
          List.of("California", "Orange County"), 139_000)));

  /**
   * Verifies that a region name written with an apostrophe is found in the text:
   * {@code Provence-Alpes-Côte d’Azur} next to the mention moves Orange to Vaucluse,
   * although Orange, California is larger.
   */
  @Test
  void testRegionNameWithAnApostropheIsFound() throws IOException {
    final String text = "Orange, in Provence-Alpes-Côte d’Azur, keeps a Roman theatre.";
    final List<LinkedCandidate> orange =
        new GeoEntityLinker(ORANGES).link(text, List.of(mentionOf(text, "Orange"))).get(0);
    assertEquals("2989317", orange.get(0).entry().recordId());
    assertTrue(orange.get(0).provinceScore() > 0.95, orange.get(0).toString());
  }

  /**
   * Verifies that a region name of a script written without spaces is found in the text:
   * the prefecture 広島県 in the sentence moves 府中市 (Fuchū) to Hiroshima, although
   * Fuchū in Tokyo is larger.
   */
  @Test
  void testRegionNameInJapaneseTextIsFound() throws IOException {
    final InMemoryGazetteer fuchu = InMemoryGazetteer.fromEntries(List.of(
        place("1863905", "府中市", 35.6689, 139.4776, "JP", List.of("東京都"), 260_000),
        place("1863904", "府中市", 34.5683, 133.2364, "JP", List.of("広島県"), 37_000)));
    final String text = "府中市は広島県の南東部にある。";
    final List<LinkedCandidate> linked =
        new GeoEntityLinker(fuchu).link(text, List.of(mentionOf(text, "府中市"))).get(0);
    assertEquals("1863904", linked.get(0).entry().recordId());
    assertTrue(linked.get(0).provinceScore() > 0.95, linked.get(0).toString());
  }

  /** Two Valencias and two Londons, the larger of each in the other country. */
  private static final InMemoryGazetteer NAMESAKES = InMemoryGazetteer.fromEntries(List.of(
      place("2509954", "Valencia", 39.4699, -0.3763, "ES", List.of("Comunidad Valenciana"),
          808_000),
      place("3625549", "Valencia", 10.1620, -68.0077, "VE", List.of("Carabobo"), 1_770_000),
      place("2643743", "London", 51.5074, -0.1278, "GB", List.of("England"), 8_567_000),
      place("6058560", "London", 42.9834, -81.2330, "CA", List.of("Ontario"), 346_765)));

  /**
   * Verifies that a country name joined to the next letters by an English possessive or a
   * hyphen still names its country, and moves the mention there.
   *
   * @param text     The text.
   * @param mention  The location mention.
   * @param expected The record id the mention resolves to.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "Valencia is Spain's third-largest city.;Valencia;2509954",
      "Valencia is Spain’s third-largest city.;Valencia;2509954",
      "A Canada-based team toured London last week.;London;6058560"
  })
  void testCountryNameBeforeAPossessiveOrHyphenCounts(String text, String mention,
      String expected) throws IOException {
    final LinkedCandidate best = new GeoEntityLinker(NAMESAKES)
        .link(text, List.of(mentionOf(text, mention))).get(0).get(0);
    assertEquals(expected, best.entry().recordId());
    assertTrue(best.countryScore() > 0.95, best.toString());
  }

  /**
   * Verifies that a country name inside a longer mention is no country evidence:
   * {@code Mexico} in {@code New Mexico} must not move Santa Fe to Mexico City.
   */
  @Test
  void testCountryNameInsideALongerMentionIsNoEvidence() throws IOException {
    final InMemoryGazetteer santaFes = InMemoryGazetteer.fromEntries(List.of(
        place("5490263", "Santa Fe", 35.6870, -105.9378, "US",
            List.of("New Mexico", "Santa Fe County"), 87_505),
        place("3836277", "Santa Fe", -31.6333, -60.7000, "AR", List.of("Santa Fe"), 490_000),
        place("3516109", "Santa Fe", 19.3667, -99.2667, "MX", List.of("Ciudad de Mexico"),
            100_000)));
    final String text = "Santa Fe, New Mexico";
    final List<LinkedCandidate> santaFe = new GeoEntityLinker(santaFes)
        .link(text, mentionsOf(text, "Santa Fe", "New Mexico")).get(0);
    assertEquals("5490263", santaFe.get(0).entry().recordId());
    for (final LinkedCandidate candidate : santaFe) {
      assertEquals(0.5, candidate.countryScore(), candidate.toString());
    }
  }

  /**
   * Verifies that a region name inside a longer mention is no region evidence:
   * {@code York} in {@code New York} is not the Ontario region around Newmarket.
   */
  @Test
  void testRegionNameInsideALongerMentionIsNoEvidence() throws IOException {
    final InMemoryGazetteer newmarkets = InMemoryGazetteer.fromEntries(List.of(
        place("6087892", "Newmarket", 44.0501, -79.4663, "CA", List.of("Ontario", "York"),
            87_942),
        place("2641690", "Newmarket", 52.2446, 0.4053, "GB", List.of("England", "Suffolk"),
            16_615)));
    final String text = "From Newmarket the coach runs to New York.";
    final List<LinkedCandidate> newmarket = new GeoEntityLinker(newmarkets)
        .link(text, mentionsOf(text, "Newmarket", "New York")).get(0);
    for (final LinkedCandidate candidate : newmarket) {
      assertEquals(0.5, candidate.provinceScore(), candidate.toString());
    }
  }

  /**
   * Verifies that the gap between a mention and its evidence counts code points, so text
   * of any script, inside or outside the Basic Multilingual Plane, weakens evidence alike:
   * with 248 code points of filler and the two spaces around it, the gap equals the
   * default decay of 250, the evidence weighs 0.5 and the score is 0.75.
   *
   * @param filler One code point, repeated between the mention and the evidence.
   */
  @ParameterizedTest
  @ValueSource(strings = {"x", "中", "😀", "𠮷", "𝔸"})
  void testEvidenceGapsCountCodePoints(String filler) throws IOException {
    final String gap = " " + filler.repeat(248) + " ";
    final String valencia = "Valencia" + gap + "Spain";
    assertEquals(0.75, new GeoEntityLinker(NAMESAKES)
        .link(valencia, List.of(mentionOf(valencia, "Valencia"))).get(0).get(0)
        .countryScore(), 1e-12);
    final String orange = "Orange" + gap + "Provence-Alpes-Côte d'Azur";
    final LinkedCandidate vaucluse = new GeoEntityLinker(ORANGES)
        .link(orange, List.of(mentionOf(orange, "Orange"))).get(0).stream()
        .filter(candidate -> candidate.entry().countryCode().equals("FR")).findFirst()
        .orElseThrow();
    assertEquals(0.75, vaucluse.provinceScore(), 1e-12);
  }

  /**
   * Verifies that a lone mention keeps the population prior: with no context, every
   * context score is neutral.
   */
  @Test
  void testLoneMentionKeepsThePrior() throws IOException {
    final List<LinkedCandidate> paris =
        new GeoEntityLinker(GAZETTEER).link("Paris", List.of(new Span(0, 5))).get(0);
    assertEquals("2988507", paris.get(0).entry().recordId());
    for (final LinkedCandidate candidate : paris) {
      assertEquals(0.5, candidate.geohashScore());
      assertEquals(0.5, candidate.countryScore());
      assertEquals(0.5, candidate.provinceScore());
    }
  }

  /**
   * Verifies that a repeated name does not support itself: two mentions of Springfield
   * leave each other's spatial and region scores neutral.
   */
  @Test
  void testRepeatedMentionDoesNotSupportItself() throws IOException {
    final String text = "Springfield and Springfield";
    final List<List<LinkedCandidate>> linked = new GeoEntityLinker(GAZETTEER)
        .link(text, List.of(new Span(0, 11), new Span(16, 27)));
    for (final List<LinkedCandidate> mention : linked) {
      for (final LinkedCandidate candidate : mention) {
        assertEquals(0.5, candidate.geohashScore());
        assertEquals(0.5, candidate.provinceScore());
      }
    }
  }

  /** Two Durangos, one in the Mexican state of that name, and two Georgias. */
  private static final InMemoryGazetteer REPEATED_NAMES = InMemoryGazetteer.fromEntries(List.of(
      place("4011743", "Durango", 24.0311, -104.6700, "MX", List.of("Durango"), 457_140),
      place("5420241", "Durango", 37.2756, -107.8800, "US", List.of("Colorado"), 23_233),
      place("614540", "Georgia", 42.0000, 43.5000, "GE", List.of(), 3_700_000),
      place("4197000", "Georgia", 32.7504, -83.5002, "US", List.of(), 10_700_000)));

  /**
   * Verifies that a repeated name is no text evidence for itself, even where it names a
   * candidate's region or country: the other mention's words are not the region name of
   * Durango, Mexico, nor the country name of Georgia, so every context score stays neutral.
   *
   * @param text   The text.
   * @param first  The first mention.
   * @param second The second mention, the last occurrence of a spelling of the same name.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "We flew to Durango and then drove around Durango.;Durango;Durango",
      "Durango? DURANGO!;Durango;DURANGO",
      "Georgia is warm, and Georgia is far.;Georgia;Georgia",
      "Ｇｅｏｒｇｉａ or Georgia;Ｇｅｏｒｇｉａ;Georgia"
  })
  void testRepeatedNameIsNoTextEvidenceForItself(String text, String first, String second)
      throws IOException {
    final int start = text.lastIndexOf(second);
    final List<Span> mentions =
        List.of(mentionOf(text, first), new Span(start, start + second.length()));
    final List<List<LinkedCandidate>> linked =
        new GeoEntityLinker(REPEATED_NAMES).link(text, mentions);
    for (final List<LinkedCandidate> mention : linked) {
      assertEquals(2, mention.size(), mention.toString());
      for (final LinkedCandidate candidate : mention) {
        assertEquals(0.5, candidate.countryScore(), candidate.toString());
        assertEquals(0.5, candidate.provinceScore(), candidate.toString());
      }
    }
  }

  /** Two Springfields and two villages named Pokrovka, each pair in two regions. */
  private static final InMemoryGazetteer MISSPELLED_NAMES = InMemoryGazetteer.fromEntries(List.of(
      place("4250542", "Springfield", 39.7817, -89.6501, "US", List.of("Illinois"), 114_394),
      place("4409896", "Springfield", 37.2153, -93.2982, "US", List.of("Missouri"), 169_176),
      place("kg-pokrovka", "Покровка", 42.3456, 78.0089, "KG", List.of("Issyk-Kul Region"),
          13_000),
      place("ru-pokrovka", "Покровка", 51.6700, 55.1600, "RU", List.of("Orenburg Oblast"),
          7_000)));

  /**
   * Verifies that a misspelled repeat of a name, which finds the same several candidates,
   * is no evidence for the name, nor the name for it: every context score of both mentions
   * stays neutral.
   *
   * @param text        The text.
   * @param name        The name.
   * @param misspelling The misspelled repeat.
   */
  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "Springfield, or Springfeld as the sign had it.;Springfield;Springfeld",
      "Покровка, или Покравка на табличке.;Покровка;Покравка"
  })
  void testMisspelledRepeatIsNoEvidenceForTheName(String text, String name,
      String misspelling) throws IOException {
    final List<List<LinkedCandidate>> linked = new GeoEntityLinker(MISSPELLED_NAMES)
        .link(text, mentionsOf(text, name, misspelling));
    for (final List<LinkedCandidate> mention : linked) {
      assertEquals(2, mention.size(), mention.toString());
      for (final LinkedCandidate candidate : mention) {
        assertEquals(0.5, candidate.geohashScore(), candidate.toString());
        assertEquals(0.5, candidate.countryScore(), candidate.toString());
        assertEquals(0.5, candidate.provinceScore(), candidate.toString());
      }
    }
  }

  /**
   * Verifies that the candidate list is capped, that an unknown name has no candidates
   * and no resolution, and that results stay aligned with the mentions.
   */
  @Test
  void testCapsAndUnknownNames() throws IOException {
    final String text = "Springfield or Atlantis";
    final List<Span> mentions = mentionsOf(text, "Springfield", "Atlantis");
    final GeoEntityLinker linker = GeoEntityLinker.builder(GAZETTEER).maxCandidates(1).build();
    final List<List<LinkedCandidate>> linked = linker.link(text, mentions);
    assertEquals(2, linked.size());
    assertEquals(1, linked.get(0).size());
    assertEquals(List.of(), linked.get(1));
    final List<GeoResolution> resolved = linker.resolve(text, mentions);
    assertEquals(List.of(mentions.get(0)), resolved.stream().map(GeoResolution::mention).toList());
    assertEquals(List.of(), linker.link(text, List.of()));
  }

  /**
   * Verifies that population scores fall back to the middle when no candidate has a
   * population.
   */
  @Test
  void testUnknownPopulationsScoreTheMiddle() throws IOException {
    final InMemoryGazetteer unknown = InMemoryGazetteer.fromEntries(List.of(
        place("a", "Riverside", 10, 10, "US", List.of(), 0),
        place("b", "Riverside", 20, 20, "US", List.of(), 0)));
    for (final LinkedCandidate candidate :
        new GeoEntityLinker(unknown).link("Riverside", List.of(new Span(0, 9))).get(0)) {
      assertEquals(0.5, candidate.populationScore());
    }
  }

  /**
   * Verifies the stricter metric settings: a threshold of 1 leaves only exact names.
   */
  @Test
  void testExactThresholdDropsTypos() throws IOException {
    final GeoEntityLinker exact = GeoEntityLinker.builder(GAZETTEER)
        .fuzzyMetric(FuzzyMetric.JARO_WINKLER).minSimilarity(1.0).build();
    assertEquals(List.of(), exact.link("Springfeild", List.of(new Span(0, 11))).get(0));
  }

  /**
   * Verifies that the linker serves the geocode annotator as any geocoder does.
   */
  @Test
  void testServesTheGeocodeAnnotator() {
    final String text = "Officials met in Springfield, Illinois after stops in Decatur and Chicago.";
    final List<Annotation<String>> entities = new ArrayList<>();
    for (final Span mention : mentionsOf(text, "Springfield", "Decatur", "Chicago")) {
      entities.add(new Annotation<>(mention, "location"));
    }
    final Document annotated = new GeocodeAnnotator(new GeoEntityLinker(GAZETTEER))
        .annotate(Document.of(text).with(Layers.ENTITIES, entities));
    assertEquals("4250542",
        annotated.get(GeocodeAnnotator.LOCATIONS).get(0).value().entry().recordId());
  }

  /**
   * {@return the rejected arguments of the builder, the linker, the weights and a linked
   * candidate, each with its exception message}
   */
  static Stream<Arguments> rejectedArguments() {
    final GeoEntityLinker.Builder builder = GeoEntityLinker.builder(GAZETTEER);
    final GeoEntityLinker linker = new GeoEntityLinker(GAZETTEER);
    final GazetteerEntry entry = place("x", "X", 0, 0, "US", List.of(), 1);
    return Stream.of(
        rejected("no gazetteer", () -> new GeoEntityLinker(null), "gazetteer must not be null"),
        rejected("no builder gazetteer", () -> GeoEntityLinker.builder(null),
            "gazetteer must not be null"),
        rejected("no metric", () -> builder.fuzzyMetric(null), "metric must not be null"),
        rejected("no weights", () -> builder.weights(null), "weights must not be null"),
        rejected("NaN threshold", () -> builder.minSimilarity(Double.NaN),
            "minSimilarity must be in [0, 1], got: NaN"),
        rejected("negative threshold", () -> builder.minSimilarity(-0.1),
            "minSimilarity must be in [0, 1], got: -0.1"),
        rejected("threshold above 1", () -> builder.minSimilarity(1.1),
            "minSimilarity must be in [0, 1], got: 1.1"),
        rejected("precision 0", () -> builder.geohashPrecision(0),
            "geohashPrecision must be in [1, 12], got: 0"),
        rejected("precision 13", () -> builder.geohashPrecision(13),
            "geohashPrecision must be in [1, 12], got: 13"),
        rejected("NaN country decay", () -> builder.countryDecay(Double.NaN),
            "countryDecay must be finite"),
        rejected("infinite country decay", () -> builder.countryDecay(Double.POSITIVE_INFINITY),
            "countryDecay must be finite"),
        rejected("short country decay", () -> builder.countryDecay(0.5),
            "countryDecay must be at least 1, got: 0.5"),
        rejected("NaN region decay", () -> builder.provinceDecay(Double.NaN),
            "provinceDecay must be finite"),
        rejected("short region decay", () -> builder.provinceDecay(0.5),
            "provinceDecay must be at least 1, got: 0.5"),
        rejected("no candidates", () -> builder.maxCandidates(0),
            "maxCandidates must be positive"),
        rejected("no text", () -> linker.link(null, List.of()), "text must not be null"),
        rejected("no mentions", () -> linker.link("Paris", null),
            "locationMentions must not be null"),
        rejected("mention beyond the text", () -> linker.link("Paris", List.of(new Span(0, 9))),
            "Mention [0..9) is outside the text, whose length is 5"),
        rejected("resolved mention beyond the text",
            () -> linker.resolve("Paris", List.of(new Span(0, 9))),
            "Mention [0..9) is outside the text, whose length is 5"),
        rejected("negative weight", () -> new LinkerWeights(-1, 1, 1, 1, 1),
            "fuzzy must not be negative"),
        rejected("infinite weight", () -> new LinkerWeights(1, Double.POSITIVE_INFINITY, 1, 1, 1),
            "geohash must be finite"),
        rejected("NaN weight", () -> new LinkerWeights(1, 1, 1, 1, Double.NaN),
            "population must be finite"),
        rejected("no positive weight", () -> new LinkerWeights(0, 0, 0, 0, 0),
            "at least one weight must be positive"),
        rejected("candidate without entry",
            () -> new LinkedCandidate(null, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
            "entry must not be null"),
        rejected("negative score", () -> new LinkedCandidate(entry, -0.1, 0.5, 0.5, 0.5, 0.5, 0.5),
            "score must be in [0, 1], got: -0.1"),
        rejected("country score above 1",
            () -> new LinkedCandidate(entry, 0.5, 0.5, 0.5, 1.1, 0.5, 0.5),
            "countryScore must be in [0, 1], got: 1.1"),
        rejected("NaN population score",
            () -> new LinkedCandidate(entry, 0.5, 0.5, 0.5, 0.5, 0.5, Double.NaN),
            "populationScore must be in [0, 1], got: NaN"));
  }

  /**
   * {@return one rejected call with its message}
   *
   * @param description The name of the case.
   * @param call        The call.
   * @param message     The exception message.
   */
  private static Arguments rejected(String description, Executable call, String message) {
    return Arguments.of(Named.of(description, call), message);
  }

  /**
   * Verifies that a bad argument is rejected with its message.
   *
   * @param call    The call.
   * @param message The exception message.
   */
  @ParameterizedTest
  @MethodSource("rejectedArguments")
  void testArgumentValidation(Executable call, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, call).getMessage());
  }

  /**
   * Verifies that only the ratios of the weights matter and that extreme weights combine
   * without overflow.
   */
  @Test
  void testWeights() {
    final LinkerWeights extreme =
        new LinkerWeights(Double.MAX_VALUE, Double.MAX_VALUE, 0, 0, 0);
    assertEquals(1.0, extreme.combine(1, 1, 0, 0, 0), 1e-12);
    assertEquals(0.5, extreme.combine(1, 0, 0, 0, 0), 1e-12);
    assertEquals(new LinkerWeights(0.30, 0.20, 0.20, 0.15, 0.15), LinkerWeights.DEFAULT);
    assertEquals(1.0, LinkerWeights.DEFAULT.combine(1, 1, 1, 1, 1), 1e-12);
    assertEquals(0.0, LinkerWeights.DEFAULT.combine(0, 0, 0, 0, 0));
    assertEquals(LinkerWeights.DEFAULT.combine(0.9, 0.4, 0.7, 0.5, 0.2),
        new LinkerWeights(6, 4, 4, 3, 3).combine(0.9, 0.4, 0.7, 0.5, 0.2), 1e-12);
    assertEquals(0.595, LinkerWeights.DEFAULT.combine(0.9, 0.4, 0.7, 0.5, 0.2), 1e-12);
    assertEquals(1.0, new LinkerWeights(1, 0, 0, 0, 0).combine(1.5, 0, 0, 0, 0));
  }
}
