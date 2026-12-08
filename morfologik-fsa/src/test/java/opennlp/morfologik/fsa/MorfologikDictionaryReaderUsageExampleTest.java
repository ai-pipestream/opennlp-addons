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
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.morfologik.fsa.MorfologikDictionaryReader.BaseFormEncoding;
import opennlp.tools.lemmatizer.DictionaryLemmatizer;

/**
 * Runs the examples of the manual chapter {@code morfologik-fsa.xml} for
 * {@link MorfologikDictionaryReader}: the sections on expanding a dictionary, on the
 * {@code .info} metadata and on the base-form encoders. Every value the chapter states is
 * asserted here, over the small dictionaries of {@link FsaTestData}.
 */
class MorfologikDictionaryReaderUsageExampleTest {

  /**
   * The example that reads a dictionary with its {@code .info} metadata.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testReadWithMetadata() throws IOException {
    final DictionaryLemmatizer lemmatizer = MorfologikDictionaryReader.read(
        FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64),
        FsaTestData.info(FsaTestData.UTF8_INFO));

    Assertions.assertArrayEquals(new String[] {"mouse", "Warszawa"},
        lemmatizer.lemmatize(new String[] {"Mice", "WARSZAWY"},
            new String[] {"NN", "subst:sg:gen:f"}));
    Assertions.assertEquals(List.of(List.of("axe", "axis")),
        lemmatizer.lemmatize(List.of("axes"), List.of("NNS")));
  }

  /**
   * The example that names the separator, encoder and charset instead of reading metadata.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testReadWithExplicitSettings() throws IOException {
    final DictionaryLemmatizer lemmatizer = MorfologikDictionaryReader.read(
        FsaTestData.stream(FsaTestData.DICTIONARY_BASE64), (byte) '+', BaseFormEncoding.SUFFIX,
        StandardCharsets.ISO_8859_1);

    Assertions.assertArrayEquals(new String[] {"cat", "dog"},
        lemmatizer.lemmatize(new String[] {"cats", "dogs"}, new String[] {"NNS", "NNS"}));
  }

  /**
   * The {@code fsa.dict.input-conversion} example: both readers expand the ligature U+FB03 and
   * turn the apostrophe U+2019 into an ASCII apostrophe before the lookup.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testInputConversion() throws IOException {
    final String[] tokens = {"can\u2019t", "O\uFB03ce"};
    final String[] tags = {"MD", "NN"};
    final String[] lemmas = {"can't", "office"};

    final DictionaryLemmatizer expanded = MorfologikDictionaryReader.read(
        FsaTestData.stream(FsaTestData.CONVERSION_DICTIONARY_BASE64),
        FsaTestData.info(FsaTestData.CONVERSION_INFO));
    Assertions.assertArrayEquals(lemmas, expanded.lemmatize(tokens, tags));

    final MorfologikLemmatizer automaton = new MorfologikLemmatizer(FsaTestData.dictionary(
        FsaTestData.CONVERSION_DICTIONARY_BASE64, FsaTestData.CONVERSION_INFO));
    Assertions.assertArrayEquals(lemmas, automaton.lemmatize(tokens, tags));
  }

  /**
   * The table of encoded bases in the encoder section, decoded under UTF-8, where U+00E4 takes
   * two bytes.
   *
   * @param encoding The encoder.
   * @param form The surface form.
   * @param encoded The encoded base.
   * @param lemma The decoded base form.
   */
  @ParameterizedTest
  @CsvSource({
      "NONE, cats, cat, cat",
      "SUFFIX, mice, Douse, mouse",
      "SUFFIX, H\u00e4user, Gaus, Haus",
      "PREFIX, gemacht, CBen, machen",
      "INFIX, aufgemacht, DCBen, aufmachen",
  })
  void testEncodedBases(BaseFormEncoding encoding, String form, String encoded, String lemma) {
    final byte[] base = new MorfologikEntryDecoder((byte) '+', encoding, StandardCharsets.UTF_8)
        .decodeBase(form.getBytes(StandardCharsets.UTF_8),
            encoded.getBytes(StandardCharsets.UTF_8));

    Assertions.assertEquals(lemma, new String(base, StandardCharsets.UTF_8));
  }
}
