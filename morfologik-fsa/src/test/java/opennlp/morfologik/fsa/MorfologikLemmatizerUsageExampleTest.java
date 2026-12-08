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

/**
 * Runs the examples of the manual chapter {@code morfologik-fsa.xml} for
 * {@link MorfologikDictionary} and {@link MorfologikLemmatizer}: the sections on looking words up
 * in the automaton and on case, normalization and charsets. Every value the chapter states is
 * asserted here, over the small dictionaries of {@link FsaTestData}.
 */
class MorfologikLemmatizerUsageExampleTest {

  /**
   * Reads a fixture dictionary for lookup.
   *
   * @param base64 The automaton fixture.
   * @param info The {@code .info} metadata text.
   * @return A lemmatizer over the dictionary.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  private MorfologikLemmatizer lemmatizer(String base64, String info) throws IOException {
    return new MorfologikLemmatizer(FsaTestData.dictionary(base64, info));
  }

  /**
   * The lookup example: the analyses of a form in stored order, and the lemmatizer over them.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testLookupAndLemmatize() throws IOException {
    final MorfologikDictionary dictionary =
        FsaTestData.dictionary(FsaTestData.UTF8_DICTIONARY_BASE64, FsaTestData.UTF8_INFO);

    Assertions.assertEquals(
        List.of(new MorfologikWordData("axe", "NNS"), new MorfologikWordData("axis", "NNS")),
        dictionary.lookup("axes"));
    // The dictionary compares forms as written; only the lemmatizer tries case variants.
    Assertions.assertEquals(List.of(), dictionary.lookup("Mice"));

    final MorfologikLemmatizer lemmatizer = new MorfologikLemmatizer(dictionary);

    Assertions.assertArrayEquals(new String[] {"mouse", "Warszawa", "O"},
        lemmatizer.lemmatize(new String[] {"Mice", "warszawy", "birds"},
            new String[] {"NN", "subst:sg:gen:f", "NNS"}));
    Assertions.assertEquals(List.of(List.of("axe", "axis")),
        lemmatizer.lemmatize(List.of("axes"), List.of("NNS")));
    Assertions.assertEquals(List.of("lead"), lemmatizer.lemmas("Led"));
  }

  /**
   * The charset example: capitals and combining marks in an ISO-8859-2 dictionary, and a word
   * the charset cannot encode.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testLatin2Dictionary() throws IOException {
    final MorfologikLemmatizer polish =
        lemmatizer(FsaTestData.LATIN2_DICTIONARY_BASE64, FsaTestData.LATIN2_INFO);

    // U+0141 ODZI in capitals, and Z U+0307 O U+0301 U+0141 WIA: capitals with combining marks.
    Assertions.assertArrayEquals(new String[] {"\u0141\u00f3d\u017a", "\u017c\u00f3\u0142w"},
        polish.lemmatize(new String[] {"\u0141ODZI", "Z\u0307O\u0301\u0141WIA"},
            new String[] {"subst:sg:gen:f", "subst:sg:gen:m2"}));
    // Cyrillic has no ISO-8859-2 encoding, so the word has no entries.
    Assertions.assertEquals(List.of(), polish.lemmas("\u0434\u043e\u043c"));
  }

  /**
   * The charset example over a windows-1251 dictionary.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testWindows1251Dictionary() throws IOException {
    final MorfologikLemmatizer russian =
        lemmatizer(FsaTestData.CP1251_DICTIONARY_BASE64, FsaTestData.CP1251_INFO);

    Assertions.assertEquals(List.of("\u0451\u0436"), russian.lemmas("\u0415\u0416\u0418"));
  }

  /**
   * The case example: the title case of the first code point, U+01C5, is not its upper case,
   * U+01C4.
   *
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @Test
  void testTitleCaseOfTheFirstCodePoint() throws IOException {
    final MorfologikLemmatizer names =
        lemmatizer(FsaTestData.UNICODE_DICTIONARY_BASE64, FsaTestData.UTF8_INFO);

    Assertions.assertEquals(List.of("\u01c5akarta"), names.lemmas("\u01c4AKARTA"));
  }
}
