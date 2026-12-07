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

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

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
    Assertions.assertEquals("toks and tags must have the same length",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> lemmatizer.lemmatize(new String[] {"a"}, new String[0])).getMessage());
    Assertions.assertEquals("toks and tags must have the same length",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> lemmatizer.lemmatize(List.of("a"), List.of())).getMessage());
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
