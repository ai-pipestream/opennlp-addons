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

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.stemmer.StemmerFactory;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks each stemmer against bundled word and expected-stem pairs. The fixture README names
 * the sources of the pairs.
 */
class LightStemmerParityTest {

  private static final String FIXTURES = "opennlp.tools.stemmer.light.LightStemmerFixtures#stemmers";

  static Stream<Arguments> norwegianFactoryCases() {
    return Stream.of(
        Arguments.of("light Bokmaal", new NorwegianLightStemmer(NorwegianVariety.BOKMAAL),
            "billigere", "billig"),
        Arguments.of("light Nynorsk", new NorwegianLightStemmer(NorwegianVariety.NYNORSK),
            "billegare", "billeg"),
        Arguments.of("minimal Bokmaal", new NorwegianMinimalStemmer(NorwegianVariety.BOKMAAL),
            "bibliotekar", "bibliotekar"),
        Arguments.of("minimal Nynorsk", new NorwegianMinimalStemmer(NorwegianVariety.NYNORSK),
            "gutar", "gut"));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testVocabularyParity(String fixture, Stemmer stemmer) throws IOException {
    assertVocabulary(fixture, stemmer, UnaryOperator.identity());
  }

  /**
   * The stemmers fold case, so every fixture word in upper case has the same stem.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testUpperCaseVocabulary(String fixture, Stemmer stemmer) throws IOException {
    assertVocabulary(fixture, stemmer, StringUtil::toUpperCase);
  }

  /**
   * The stemmers compose accents, so every fixture word in Normalization Form D has the same
   * stem.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testDecomposedVocabulary(String fixture, Stemmer stemmer) throws IOException {
    assertVocabulary(fixture, stemmer, word -> Normalizer.normalize(word, Normalizer.Form.NFD));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testFactoryCreatesNewStemmer(String fixture, Stemmer stemmer) {
    final StemmerFactory factory = (StemmerFactory) stemmer;
    final Stemmer first = factory.newStemmer();
    final Stemmer second = factory.newStemmer();
    assertNotSame(stemmer, first);
    assertNotSame(first, second);
    assertEquals(stemmer.stem("examples").toString(), first.stem("examples").toString());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("norwegianFactoryCases")
  void testNorwegianFactoryPreservesVariety(
      String description, StemmerFactory factory, String word, String expected) {
    assertEquals(expected, factory.newStemmer().stem(word).toString(), description);
  }

  /**
   * Stems every word of a fixture, in the given form, and compares it with its expected stem.
   *
   * @param fixture The fixture name.
   * @param stemmer The stemmer under test.
   * @param form    Turns a fixture word into the form the stemmer is given.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  private void assertVocabulary(String fixture, Stemmer stemmer, UnaryOperator<String> form)
      throws IOException {
    final List<String[]> pairs = pairs(fixture);
    assertTrue(pairs.size() >= 50, fixture + " fixture must not be empty or truncated");
    for (final String[] pair : pairs) {
      final String word = form.apply(pair[0]);
      assertEquals(pair[1], stemmer.stem(word).toString(), fixture + " must stem <" + word + ">");
    }
  }

  /**
   * Reads the word and expected-stem pairs of a fixture.
   *
   * @param fixture The fixture name.
   * @return The pairs, each a word and its expected stem.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  private List<String[]> pairs(String fixture) throws IOException {
    final List<String[]> pairs = new ArrayList<>();
    try (InputStream in = LightStemmerParityTest.class.getResourceAsStream(fixture + ".tsv")) {
      assertNotNull(in, "missing fixture " + fixture + ".tsv");
      final BufferedReader reader =
          new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8));
      String line;
      while ((line = reader.readLine()) != null) {
        final int tab = line.indexOf('\t');
        assertTrue(tab > 0,
            fixture + ".tsv line " + (pairs.size() + 1) + " is not a word/stem pair: " + line);
        pairs.add(new String[] {line.substring(0, tab), line.substring(tab + 1)});
      }
    }
    return pairs;
  }
}
