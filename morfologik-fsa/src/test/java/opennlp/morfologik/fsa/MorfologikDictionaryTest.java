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
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.lemmatizer.DictionaryLemmatizer;
import opennlp.tools.util.InvalidFormatException;

/** Tests looking words up in a Morfologik automaton without expanding it. */
class MorfologikDictionaryTest {

  /**
   * @return The UTF-8 fixture dictionary.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  private static MorfologikDictionary utf8() throws IOException {
    return MorfologikDictionary.read(FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64),
        FsaTestData.info(FsaTestData.UTF8_INFO));
  }

  @ParameterizedTest
  @ValueSource(strings = {FsaTestData.DICTIONARY_BASE64, FsaTestData.FSA5_DICTIONARY_BASE64})
  void testLooksUpMorfologikBuiltDictionaries(String base64) throws IOException {
    final MorfologikDictionary dictionary = MorfologikDictionary.read(
        FsaTestData.stream(base64), FsaTestData.info(FsaTestData.ISO_INFO));
    Assertions.assertEquals(List.of(new MorfologikWordData("mouse", "NN")),
        dictionary.lookup("mice"));
    Assertions.assertEquals(List.of(new MorfologikWordData("cat", "NN")),
        dictionary.lookup("cat"));
    Assertions.assertEquals(List.of(new MorfologikWordData("cat", "NNS")),
        dictionary.lookup("cats"));
    Assertions.assertEquals(List.of(), dictionary.lookup("dog"));
  }

  @Test
  void testReturnsEveryTagAndLemmaOfAForm() throws IOException {
    final MorfologikDictionary dictionary = utf8();
    Assertions.assertEquals(List.of(new MorfologikWordData("lead", "NN"),
        new MorfologikWordData("lead", "VB")), dictionary.lookup("lead"));
    Assertions.assertEquals(List.of(new MorfologikWordData("axe", "NNS"),
        new MorfologikWordData("axis", "NNS")), dictionary.lookup("axes"));
    Assertions.assertEquals(List.of(new MorfologikWordData("Haus", "NN")),
        dictionary.lookup("Häuser"));
    Assertions.assertEquals(List.of(new MorfologikWordData("xyz", "")),
        dictionary.lookup("xyz"));
  }

  @Test
  void testComparesFormsAsWritten() throws IOException {
    final MorfologikDictionary dictionary = utf8();
    Assertions.assertEquals(List.of(new MorfologikWordData("Warszawa", "subst:sg:gen:f")),
        dictionary.lookup("Warszawy"));
    Assertions.assertEquals(List.of(), dictionary.lookup("warszawy"));
    Assertions.assertEquals(List.of(), dictionary.lookup("MICE"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"", "mice+", "+", "猫", "\ud800"})
  void testFindsNothingForFormsTheAutomatonCannotHold(String word) throws IOException {
    final MorfologikDictionary dictionary = MorfologikDictionary.read(
        FsaTestData.stream(FsaTestData.DICTIONARY_BASE64), FsaTestData.info(FsaTestData.ISO_INFO));
    Assertions.assertEquals(List.of(), dictionary.lookup(word));
  }

  /**
   * An entry that does not decode under the metadata, here an ISO-8859-2 dictionary whose
   * metadata declares UTF-8 or the PREFIX encoder, fails the lookup and names the form
   * instead of being left out.
   *
   * @param info The wrong metadata.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "fsa.dict.separator=+\nfsa.dict.encoding=UTF-8\nfsa.dict.encoder=SUFFIX\n",
      "fsa.dict.separator=+\nfsa.dict.encoding=ISO-8859-2\nfsa.dict.encoder=PREFIX\n"})
  void testReportsEntriesThatDoNotDecode(String info) throws IOException {
    final MorfologikDictionary dictionary =
        FsaTestData.dictionary(FsaTestData.LATIN2_DICTIONARY_BASE64, info);
    final UncheckedIOException error = Assertions.assertThrows(UncheckedIOException.class,
        () -> dictionary.lookup("Krakowa"));
    Assertions.assertInstanceOf(InvalidFormatException.class, error.getCause());
    Assertions.assertTrue(error.getCause().getMessage().contains("Krakowa"),
        error.getCause().getMessage());
  }

  @Test
  void testAppliesTheInputConversion() throws IOException {
    final MorfologikDictionary dictionary = MorfologikDictionary.read(
        FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64),
        FsaTestData.info(FsaTestData.UTF8_INFO + "fsa.dict.input-conversion=ae ä\n"));
    Assertions.assertEquals(List.of(new MorfologikWordData("Haus", "NN")),
        dictionary.lookup("Haeuser"));
  }

  /** The automaton lookup agrees with the reader that expands every entry. */
  @ParameterizedTest
  @ValueSource(strings = {"lead", "led", "axes", "mice", "xyz"})
  void testAgreesWithTheExpandedReader(String word) throws IOException {
    final DictionaryLemmatizer expanded = MorfologikDictionaryReader.read(
        FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64),
        FsaTestData.info(FsaTestData.UTF8_INFO));
    for (final MorfologikWordData data : utf8().lookup(word)) {
      Assertions.assertTrue(expanded.lemmatize(List.of(word), List.of(data.tag())).get(0)
          .contains(data.lemma()), word + " " + data);
    }
  }

  @Test
  void testSharedAcrossThreads() throws Exception {
    final MorfologikDictionary dictionary = utf8();
    final ExecutorService executor = Executors.newFixedThreadPool(4);
    try {
      final List<Future<List<MorfologikWordData>>> results = new ArrayList<>();
      for (int i = 0; i < 64; i++) {
        final String word = i % 2 == 0 ? "axes" : "led";
        results.add(executor.submit(() -> dictionary.lookup(word)));
      }
      for (int i = 0; i < results.size(); i++) {
        Assertions.assertEquals(dictionary.lookup(i % 2 == 0 ? "axes" : "led"),
            results.get(i).get());
      }
    } finally {
      executor.shutdownNow();
    }
  }

  @Test
  void testRejectsInvalidArguments() throws IOException {
    Assertions.assertEquals("dictionary must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> MorfologikDictionary.read(null,
            FsaTestData.info(FsaTestData.UTF8_INFO))).getMessage());
    Assertions.assertEquals("info must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> MorfologikDictionary.read(
            FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64), null)).getMessage());
    final MorfologikDictionary dictionary = utf8();
    Assertions.assertEquals("word must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> dictionary.lookup(null)).getMessage());
  }
}
