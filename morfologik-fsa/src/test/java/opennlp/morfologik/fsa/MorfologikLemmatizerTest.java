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

package opennlp.morfologik.fsa;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

/** Tests lemmatizing through a Morfologik automaton without expanding it. */
class MorfologikLemmatizerTest {

  /**
   * @return A lemmatizer over the UTF-8 fixture dictionary.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  private static MorfologikLemmatizer lemmatizer() throws IOException {
    return new MorfologikLemmatizer(MorfologikDictionary.read(
        FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64),
        FsaTestData.info(FsaTestData.UTF8_INFO)));
  }

  @ParameterizedTest
  @CsvSource({
      "mice, NN, mouse",
      "Mice, NN, mouse",
      "MICE, NN, mouse",
      "mice, NNS, O",
      "led, VBD, lead",
      "axes, NNS, axe",
      "Warszawy, subst:sg:gen:f, Warszawa",
      "warszawy, subst:sg:gen:f, Warszawa",
      "WARSZAWY, subst:sg:gen:f, Warszawa",
      "Häuser, NN, Haus",
      "HÄUSER, NN, Haus",
      "birds, NNS, O"})
  void testLemmatizesTheFirstLemmaOfTheTag(String token, String tag, String lemma)
      throws IOException {
    Assertions.assertArrayEquals(new String[] {lemma},
        lemmatizer().lemmatize(new String[] {token}, new String[] {tag}));
  }

  /**
   * A token whose accents are decomposed finds the composed form the dictionary stores, in
   * UTF-8 and in single-byte charsets that cannot encode a combining mark at all.
   *
   * @param base64 The automaton fixture.
   * @param info The {@code .info} metadata.
   * @param token The token with combining marks.
   * @param tag The tag.
   * @param lemma The expected lemma.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @ParameterizedTest
  @MethodSource("decomposedTokens")
  void testFindsComposedFormsOfDecomposedTokens(String base64, String info, String token,
      String tag, String lemma) throws IOException {
    final MorfologikLemmatizer lemmatizer =
        new MorfologikLemmatizer(FsaTestData.dictionary(base64, info));
    Assertions.assertArrayEquals(new String[] {lemma},
        lemmatizer.lemmatize(new String[] {token}, new String[] {tag}));
    Assertions.assertEquals(List.of(lemma), lemmatizer.lemmas(token));
  }

  /** {@return decomposed tokens with the dictionary that holds their composed form} */
  private static Stream<Arguments> decomposedTokens() {
    return Stream.of(
        Arguments.of(FsaTestData.UTF8_DICTIONARY_BASE64, FsaTestData.UTF8_INFO,
            "Ha\u0308user", "NN", "Haus"),
        Arguments.of(FsaTestData.UTF8_DICTIONARY_BASE64, FsaTestData.UTF8_INFO,
            "HA\u0308USER", "NN", "Haus"),
        Arguments.of(FsaTestData.LATIN2_DICTIONARY_BASE64, FsaTestData.LATIN2_INFO,
            "Krako\u0301w", "subst:sg:nom:m3", "Krak\u00f3w"),
        Arguments.of(FsaTestData.LATIN2_DICTIONARY_BASE64, FsaTestData.LATIN2_INFO,
            "Z\u0307O\u0301\u0141WIA", "subst:sg:gen:m2", "\u017c\u00f3\u0142w"),
        Arguments.of(FsaTestData.CP1251_DICTIONARY_BASE64, FsaTestData.CP1251_INFO,
            "\u0435\u0308\u0436", "NN", "\u0451\u0436"));
  }

  /**
   * The case variants map code points, so all-capital tokens in Latin, Cyrillic and Deseret
   * find their stored forms, and the title case of a digraph is its title-case letter, not its
   * capital.
   *
   * @param base64 The automaton fixture.
   * @param info The {@code .info} metadata.
   * @param token The token.
   * @param tag The tag.
   * @param lemma The expected lemma.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @ParameterizedTest
  @MethodSource("caseVariants")
  void testFindsCaseVariantsByCodePoint(String base64, String info, String token, String tag,
      String lemma) throws IOException {
    Assertions.assertArrayEquals(new String[] {lemma},
        new MorfologikLemmatizer(FsaTestData.dictionary(base64, info))
            .lemmatize(new String[] {token}, new String[] {tag}));
  }

  /** {@return tokens whose stored form differs in case, with the expected lemma} */
  private static Stream<Arguments> caseVariants() {
    final String latin2 = FsaTestData.LATIN2_DICTIONARY_BASE64;
    final String cp1251 = FsaTestData.CP1251_DICTIONARY_BASE64;
    final String unicode = FsaTestData.UNICODE_DICTIONARY_BASE64;
    return Stream.of(
        Arguments.of(latin2, FsaTestData.LATIN2_INFO, "KRAKOWA", "subst:sg:gen:m3",
            "Krak\u00f3w"),
        Arguments.of(latin2, FsaTestData.LATIN2_INFO, "\u0141ODZI", "subst:sg:gen:f",
            "\u0141\u00f3d\u017a"),
        Arguments.of(latin2, FsaTestData.LATIN2_INFO, "\u0142odzi", "subst:sg:gen:f",
            "\u0141\u00f3d\u017a"),
        Arguments.of(latin2, FsaTestData.LATIN2_INFO, "\u017b\u00d3\u0141WIA", "subst:sg:gen:m2",
            "\u017c\u00f3\u0142w"),
        Arguments.of(cp1251, FsaTestData.CP1251_INFO, "\u041c\u041e\u0421\u041a\u0412\u042b",
            "subst:sg:gen:f", "\u041c\u043e\u0441\u043a\u0432\u0430"),
        Arguments.of(cp1251, FsaTestData.CP1251_INFO, "\u0415\u0416\u0418", "NNS",
            "\u0451\u0436"),
        Arguments.of(unicode, FsaTestData.UTF8_INFO,
            "\uD801\uDC14\uD801\uDC07\uD801\uDC1D\uD801\uDC00\uD801\uDC21\uD801\uDC07"
                + "\uD801\uDC13", "NNP", FsaTestData.DESERET),
        Arguments.of(unicode, FsaTestData.UTF8_INFO,
            "\uD801\uDC3C\uD801\uDC2F\uD801\uDC45\uD801\uDC28\uD801\uDC49\uD801\uDC2F"
                + "\uD801\uDC3B", "NNP", FsaTestData.DESERET),
        Arguments.of(unicode, FsaTestData.UTF8_INFO, "\u01c4AKARTA", "NNP", FsaTestData.DZAKARTA),
        Arguments.of(unicode, FsaTestData.UTF8_INFO, "\u01c6akarta", "NNP", FsaTestData.DZAKARTA),
        Arguments.of(unicode, FsaTestData.UTF8_INFO, "ISTANBUL", "NNP", "Istanbul"));
  }

  /**
   * Case mapping does not depend on the default locale: under Turkish rules {@code I} would
   * lower-case to the dotless U+0131, and {@code MICE} would become {@code m\u0131ce} and miss
   * {@code mice}.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testCaseVariantsIgnoreTheDefaultLocale() throws IOException {
    final Locale defaultLocale = Locale.getDefault();
    Locale.setDefault(Locale.of("tr", "TR"));
    try {
      Assertions.assertEquals(List.of("mouse"), lemmatizer().lemmas("MICE"));
    } finally {
      Locale.setDefault(defaultLocale);
    }
  }

  @Test
  void testListsEveryLemmaOfTheTag() throws IOException {
    Assertions.assertEquals(List.of(List.of("axe", "axis"), List.of("lead"), List.of("O")),
        lemmatizer().lemmatize(List.of("axes", "lead", "birds"), List.of("NNS", "VB", "NNS")));
  }

  @Test
  void testListsLemmasWithoutATag() throws IOException {
    final MorfologikLemmatizer lemmatizer = lemmatizer();
    Assertions.assertEquals(List.of("axe", "axis"), lemmatizer.lemmas("axes"));
    Assertions.assertEquals(List.of("lead"), lemmatizer.lemmas("lead"));
    Assertions.assertEquals(List.of("lead"), lemmatizer.lemmas("Led"));
    Assertions.assertEquals(List.of("Warszawa"), lemmatizer.lemmas("warszawy"));
    Assertions.assertEquals(List.of(), lemmatizer.lemmas("birds"));
  }

  @Test
  void testRejectsInvalidArguments() throws IOException {
    final MorfologikLemmatizer lemmatizer = lemmatizer();
    Assertions.assertEquals("dictionary must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> new MorfologikLemmatizer(null)).getMessage());
    Assertions.assertEquals("toks and tags must have the same length: 1 != 0",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> lemmatizer.lemmatize(new String[] {"a"}, new String[0])).getMessage());
    Assertions.assertEquals("toks and tags must have the same length: 0 != 2",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> lemmatizer.lemmatize(List.of(), List.of("NN", "VB"))).getMessage());
    Assertions.assertEquals("toks must not be null", Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> lemmatizer.lemmatize((String[]) null, new String[0])).getMessage());
    Assertions.assertEquals("tags[0] must not be null", Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> lemmatizer.lemmatize(new String[] {"a"}, new String[] {null})).getMessage());
    Assertions.assertEquals("word must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> lemmatizer.lemmas(null)).getMessage());
  }
}
