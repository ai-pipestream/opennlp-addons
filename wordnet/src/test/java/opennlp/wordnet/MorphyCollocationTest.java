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

package opennlp.wordnet;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Tests Morphy's handling of collocations and of the {@code -ful} noun ending over a small
 * WN-LMF lexicon with multiword lemmas.
 */
class MorphyCollocationTest {

  /** Lemma and WN-LMF part of speech of every entry of the fixture lexicon. */
  private static final String[][] ENTRIES = {
      {"attorney", "n"}, {"attorney general", "n"}, {"general", "n"},
      {"spoon", "n"}, {"spoonful", "n"}, {"cup", "n"},
      {"mother", "n"}, {"mother-in-law", "n"}, {"law", "n"},
      {"look", "v"}, {"look up", "v"}, {"give", "v"}, {"give ground", "v"},
      {"grind", "v"}, {"ground", "n"},
  };

  private static MorphyLemmatizer morphy;

  @BeforeAll
  static void setUp(@TempDir Path exceptions) throws IOException {
    morphy = new MorphyLemmatizer(MorphyFixtures.lexicon(ENTRIES),
        MorphyFixtures.exceptions(exceptions, "", "ground grind\n", "", ""));
  }

  /**
   * Lemmatizes one token.
   *
   * @param token The token.
   * @param tag The part-of-speech tag.
   * @return The first lemma.
   */
  private static String lemma(String token, String tag) {
    return morphy.lemmatize(new String[] {token}, new String[] {tag})[0];
  }

  @ParameterizedTest
  @CsvSource({
      // Each word of a collocation is morphed, and the result must be in the lexicon.
      "attorneys general, NNS, attorney general",
      "attorneys_general, NNS, attorney general",
      "attorneys generals, NNS, attorney general",
      "mothers-in-law, NNS, mother-in-law",
      "looking up, VBG, look up",
      "looked_up, VBD, look up",
      // A verb collocation also tries inflecting its first word only.
      "gives ground, VBZ, give ground",
      // A noun ending in -ful keeps the ending and morphs what precedes it.
      "spoonsful, NNS, spoonful",
      // A collocation already in the lexicon is its own lemma.
      "attorney general, NN, attorney general",
  })
  void testLemmatizesCollocations(String token, String tag, String lemma) {
    assertEquals(lemma, lemma(token, tag));
  }

  @ParameterizedTest
  @CsvSource({
      // The morphed collocation must be in the lexicon.
      "attorneys at law, NNS",
      // The -ful rule needs both the stem and the result in the lexicon.
      "cupsful, NNS",
      // Adverbs have no detachment rules.
      "lookings up, RB",
  })
  void testUnknownCollocationsYieldMarker(String token, String tag) {
    assertEquals(MorphyLemmatizer.UNKNOWN_LEMMA, lemma(token, tag));
  }

  @Test
  void testListFormReturnsTheCollocationLemma() {
    assertEquals(List.of(List.of("attorney general"), List.of("look up")),
        morphy.lemmatize(List.of("attorneys general", "looks up"), List.of("NNS", "VBZ")));
  }
}
