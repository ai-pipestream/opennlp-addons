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

package opennlp.tools.stemmer.light;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotatorProvider;
import opennlp.tools.document.Layers;
import opennlp.tools.stemmer.StemmerAnnotator;
import opennlp.tools.stemmer.StemmerAnnotatorProvider;
import opennlp.tools.util.Span;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests choosing a light or minimal stemmer by name through the provider SPI. */
class LightStemmerAnnotatorProviderTest {

  private final LightStemmerAnnotatorProvider provider = new LightStemmerAnnotatorProvider();

  @Test
  void testName() {
    assertEquals("light-stemmer", provider.name());
  }

  @ParameterizedTest
  @ValueSource(strings = {"english-minimal", "finnish-light", "french-light", "french-minimal",
      "german-light", "german-minimal", "hungarian-light", "italian-light", "norwegian-light",
      "norwegian-minimal", "portuguese-light", "russian-light", "spanish-light",
      "spanish-minimal", "swedish-light", "swedish-minimal", "GERMAN-LIGHT"})
  void testSupportsEveryAlgorithm(String algorithm) {
    assertTrue(provider.supports(algorithm(algorithm)), algorithm);
  }

  @ParameterizedTest
  @ValueSource(strings = {"bokmaal", "nynorsk", "both", "NYNORSK"})
  void testSupportsNorwegianVarieties(String variety) {
    assertTrue(provider.supports(ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "norwegian-light",
        LightStemmerAnnotatorProvider.VARIETY_OPTION, variety))), variety);
  }

  @Test
  void testRejectsOtherSpecs() {
    assertFalse(provider.supports(ProviderSpec.empty()), "an absent algorithm");
    assertFalse(provider.supports(algorithm("")), "an empty algorithm");
    assertFalse(provider.supports(algorithm(" german-light")), "an algorithm with a space");
    assertFalse(provider.supports(ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.VARIETY_OPTION, "nynorsk"))), "a variety alone");
    assertFalse(provider.supports(algorithm("german")), "a Snowball algorithm");
    assertFalse(provider.supports(algorithm("porter")), "the Porter stemmer");
    assertFalse(provider.supports(algorithm("klingon-light")), "an unknown algorithm");
    assertFalse(provider.supports(ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "german-light",
        LightStemmerAnnotatorProvider.VARIETY_OPTION, "bokmaal"))),
        "a variety for a language without one");
    assertFalse(provider.supports(ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "norwegian-light",
        LightStemmerAnnotatorProvider.VARIETY_OPTION, "riksmaal"))), "an unknown variety");
    assertFalse(provider.supports(ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "german-light", "language", "de"))),
        "another option");
    assertFalse(provider.supports(ProviderSpec.of(Path.of("model.bin"),
        Map.of(LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "german-light"))), "a location");
  }

  @Test
  void testRejectsInvalidArguments() {
    assertEquals("spec must not be null",
        assertThrows(IllegalArgumentException.class, () -> provider.supports(null))
            .getMessage());
    assertEquals("spec must not be null",
        assertThrows(IllegalArgumentException.class, () -> provider.create(null)).getMessage());
    assertEquals("Unsupported spec: " + algorithm("german"),
        assertThrows(IllegalArgumentException.class, () -> provider.create(algorithm("german")))
            .getMessage());
    final ProviderSpec riksmaal = ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "norwegian-minimal",
        LightStemmerAnnotatorProvider.VARIETY_OPTION, "riksmaal"));
    assertEquals("Unsupported spec: " + riksmaal,
        assertThrows(IllegalArgumentException.class, () -> provider.create(riksmaal))
            .getMessage());
  }

  /**
   * Every algorithm stems a token as a tokenizer gives it, capital letters included.
   *
   * @param algorithm The algorithm name.
   * @param word      The token.
   * @param stem      The expected stem.
   */
  @ParameterizedTest(name = "{0}: {1} -> {2}")
  @CsvSource({
      "english-minimal, Ponies, pony",
      "finnish-light, Taloissa, talo",
      "french-light, Chevaux, cheval",
      "french-minimal, Maisons, maison",
      "german-light, Häusern, haus",
      "german-minimal, Häuser, haus",
      "hungarian-light, Házakban, haz",
      "italian-light, Ragazzi, ragazz",
      "norwegian-light, Hemmeligheten, hemmelig",
      "norwegian-minimal, Husene, hus",
      "portuguese-light, Doutores, doutor",
      "russian-light, Книгами, книг",
      "spanish-light, Chicas, chic",
      "spanish-minimal, Camiones, camion",
      "swedish-light, Flickorna, flick",
      "swedish-minimal, Pojkarna, pojk"})
  void testCreatesStemmingAnnotator(String algorithm, String word, String stem) {
    final ProviderSpec spec = algorithm(algorithm);
    final DocumentAnnotator annotator = provider.create(spec);
    assertInstanceOf(StemmerAnnotator.class, annotator);
    assertNotSame(annotator, provider.create(spec), "each call creates its own annotator");
    assertEquals(List.of(stem), stems(annotator, word));
  }

  @Test
  void testNorwegianVarietyChoosesTheEndings() {
    final ProviderSpec bokmaal = algorithm("norwegian-minimal");
    final ProviderSpec nynorsk = ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "norwegian-minimal",
        LightStemmerAnnotatorProvider.VARIETY_OPTION, "nynorsk"));
    final ProviderSpec both = ProviderSpec.of(Map.of(
        LightStemmerAnnotatorProvider.ALGORITHM_OPTION, "norwegian-minimal",
        LightStemmerAnnotatorProvider.VARIETY_OPTION, "both"));
    // "ar" is a Nynorsk plural ending only, as in "gutar".
    assertEquals(List.of("gutar"), stems(provider.create(bokmaal), "gutar"));
    assertEquals(List.of("gut"), stems(provider.create(nynorsk), "gutar"));
    assertEquals(List.of("gut"), stems(provider.create(both), "gutar"));
  }

  @Test
  void testRegisteredBesideTheCoreStemmerProvider() {
    final Providers<DocumentAnnotatorProvider> providers =
        Providers.of(DocumentAnnotatorProvider.class);
    assertInstanceOf(LightStemmerAnnotatorProvider.class,
        providers.byName(LightStemmerAnnotatorProvider.NAME).orElseThrow());
    assertInstanceOf(LightStemmerAnnotatorProvider.class,
        providers.select(algorithm("german-light")));
    assertInstanceOf(StemmerAnnotatorProvider.class, providers.select(algorithm("german")),
        "Snowball names stay with the core provider");
  }

  /**
   * @param algorithm The algorithm option value.
   * @return A spec with only the algorithm option.
   */
  private ProviderSpec algorithm(String algorithm) {
    return ProviderSpec.of(Map.of(LightStemmerAnnotatorProvider.ALGORITHM_OPTION, algorithm));
  }

  /**
   * @param annotator The stemming annotator.
   * @param word One token.
   * @return The stems the annotator gives the token.
   */
  private List<String> stems(DocumentAnnotator annotator, String word) {
    final Document document = Document.of(word).with(Layers.TOKENS,
        List.of(new Annotation<>(new Span(0, word.length()), word)));
    return annotator.annotate(document).get(StemmerAnnotator.STEMS).stream()
        .map(Annotation::value).toList();
  }
}
