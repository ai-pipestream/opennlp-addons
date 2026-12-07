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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.wordnet.LexicalKnowledgeBase;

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
    Files.writeString(exceptions.resolve("noun.exc"), "", StandardCharsets.ISO_8859_1);
    Files.writeString(exceptions.resolve("verb.exc"), "ground grind\n",
        StandardCharsets.ISO_8859_1);
    Files.writeString(exceptions.resolve("adj.exc"), "", StandardCharsets.ISO_8859_1);
    Files.writeString(exceptions.resolve("adv.exc"), "", StandardCharsets.ISO_8859_1);
    morphy = new MorphyLemmatizer(lexicon(), MorphyExceptions.load(exceptions));
  }

  /**
   * Builds the fixture lexicon, one synset per entry.
   *
   * @return The lexicon.
   * @throws IOException Thrown if the generated document cannot be read.
   */
  private static LexicalKnowledgeBase lexicon() throws IOException {
    final StringBuilder entries = new StringBuilder();
    final StringBuilder synsets = new StringBuilder();
    for (int i = 0; i < ENTRIES.length; i++) {
      entries.append("<LexicalEntry id=\"e").append(i).append("\"><Lemma writtenForm=\"")
          .append(ENTRIES[i][0]).append("\" partOfSpeech=\"").append(ENTRIES[i][1])
          .append("\"/><Sense id=\"s").append(i).append("\" synset=\"y").append(i)
          .append("\"/></LexicalEntry>");
      synsets.append("<Synset id=\"y").append(i).append("\" partOfSpeech=\"")
          .append(ENTRIES[i][1]).append("\" members=\"e").append(i).append("\"/>");
    }
    final String document = "<LexicalResource><Lexicon id=\"c\" label=\"c\" language=\"en\""
        + " version=\"1\">" + entries + synsets + "</Lexicon></LexicalResource>";
    return WnLmfReader.read(
        new ByteArrayInputStream(document.getBytes(StandardCharsets.UTF_8)), "collocations");
  }

  /**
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
