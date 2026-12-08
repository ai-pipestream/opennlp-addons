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

import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.IntStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The shared contract of the light and minimal stemmers: argument checks, case folding,
 * composition of accents, code point handling, {@code stemAll} and thread safety.
 */
class LightStemmerContractTest {

  private static final String FIXTURES = "opennlp.tools.stemmer.light.LightStemmerFixtures#stemmers";

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testNullIsRejected(String fixture, Stemmer stemmer) {
    assertEquals("word must not be null",
        assertThrows(IllegalArgumentException.class, () -> stemmer.stem(null)).getMessage());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testEmptyInputStaysEmpty(String fixture, Stemmer stemmer) {
    assertEquals("", stemmer.stem("").toString());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testStemAllReturnsTheSingleStem(String fixture, Stemmer stemmer) {
    final List<CharSequence> all = stemmer.stemAll("running");
    assertEquals(1, all.size());
    assertEquals(stemmer.stem("running").toString(), all.get(0).toString());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testAcceptsNonStringCharSequences(String fixture, Stemmer stemmer) {
    final String word = "häusern";
    assertEquals(stemmer.stem(word).toString(), stemmer.stem(new StringBuilder(word)).toString());
  }

  /**
   * Upper case and decomposed accents give the stem of the lower case NFC word, and a
   * supplementary character counts as one letter in the length conditions of the rules.
   *
   * @param fixture The stemmer configuration.
   * @param word    The input word.
   * @param stem    The expected stem.
   */
  @ParameterizedTest(name = "{0}: {1} -> {2}")
  @CsvSource({
      "en-minimal, PONIES, pony",
      "en-minimal, \uD835\uDC31s, \uD835\uDC31s",
      "de-light, HÄUSERN, haus",
      "de-light, Ha\u0308usern, haus",
      "de-minimal, HÄUSER, haus",
      "es-light, CHICAS, chic",
      "es-minimal, ANA\u0301LISIS, analisis",
      "fi-light, TALOISSA, talo",
      "fi-light, \uD835\uDC31\uD835\uDC32a, \uD835\uDC31\uD835\uDC32a",
      "fr-light, CHEVAUX, cheval",
      "fr-minimal, \uD835\uDC31\uD835\uDC32es, \uD835\uDC31\uD835\uDC32es",
      "hu-light, ha\u0301zakban, haz",
      "it-light, RAGAZZI, ragazz",
      "no-light-bokmaal, HEMMELIGHETEN, hemmelig",
      "no-minimal-nynorsk, GUTAR, gut",
      "pt-light, BOTO\u0303ES, bota",
      "ru-light, КНИГАМИ, книг",
      "sv-light, FLICKORNA, flick",
      "sv-minimal, FLICKORNA, flick"
  })
  void testInputForms(String fixture, String word, String stem) {
    assertEquals(stem, LightStemmerFixtures.STEMMERS.get(fixture).stem(word).toString());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testSupplementaryPrefixRemainsIntact(String fixture, Stemmer stemmer) {
    final String result = stemmer.stem("\uD83D\uDE00tests").toString();
    assertTrue(result.length() >= 2);
    assertEquals(0x1F600, result.codePointAt(0));
  }

  /**
   * Supplementary characters before, inside and after the endings never lose half of their
   * surrogate pair.
   *
   * @param fixture The stemmer configuration.
   * @param stemmer The stemmer under test.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testSurrogatePairsStayWhole(String fixture, Stemmer stemmer) {
    for (final String word : List.of("tests\uD83D\uDE00", "te\uD83D\uDE00sts",
        "häu\uD835\uDC31ern", "\uD835\uDC31\uD835\uDC31\uD835\uDC31\uD835\uDC31a",
        "maison\uD83D\uDE00\uD83D\uDE00s", "\uD801\uDC28\uD801\uDC28\uD801\uDC28\uD801\uDC28es")) {
      final String stem = stemmer.stem(word).toString();
      assertTrue(stem.codePoints().noneMatch(StringUtil::isUnpairedSurrogate),
          fixture + " split a surrogate pair of <" + word + ">: <" + stem + ">");
    }
  }

  /**
   * An unpaired surrogate is no letter of any rule, so it is kept as it is.
   *
   * @param fixture The stemmer configuration.
   * @param stemmer The stemmer under test.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testUnpairedSurrogateIsKept(String fixture, Stemmer stemmer) {
    assertEquals("\uDC00", stemmer.stem("\uDC00").toString());
    assertEquals("\uD800", stemmer.stem("\uD800").toString());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(FIXTURES)
  void testConcurrentCallsMatchSerialResults(String fixture, Stemmer stemmer) throws Exception {
    final List<String> words = List.of(
        "running", "häusern", "maisons", "házak",
        "домами", "flickorna");
    final List<String> expected = words.stream()
        .map(word -> stemmer.stem(word).toString())
        .toList();
    final List<Callable<String>> calls = IntStream.range(0, 256)
        .mapToObj(index -> (Callable<String>) () -> stemmer.stem(
            words.get(index % words.size())).toString())
        .toList();

    try (ExecutorService executor = Executors.newFixedThreadPool(8)) {
      final List<Future<String>> results = executor.invokeAll(calls);
      for (int index = 0; index < results.size(); index++) {
        assertEquals(expected.get(index % expected.size()), results.get(index).get());
      }
    }
  }

  @Test
  void testNorwegianVarietyValidation() {
    assertEquals("first must not be null", assertThrows(IllegalArgumentException.class,
        () -> new NorwegianLightStemmer(null)).getMessage());
    assertEquals("more must not be null", assertThrows(IllegalArgumentException.class,
        () -> new NorwegianLightStemmer(NorwegianVariety.BOKMAAL, (NorwegianVariety[]) null))
        .getMessage());
    assertEquals("more[0] must not be null", assertThrows(IllegalArgumentException.class,
        () -> new NorwegianMinimalStemmer(NorwegianVariety.BOKMAAL, (NorwegianVariety) null))
        .getMessage());
    assertEquals("more[1] must not be null", assertThrows(IllegalArgumentException.class,
        () -> new NorwegianMinimalStemmer(NorwegianVariety.BOKMAAL, NorwegianVariety.NYNORSK,
            null)).getMessage());
  }
}
