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
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.WordNetPOS;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class MorphyLemmatizerTest {

  private static MorphyLemmatizer morphy() {
    return new MorphyLemmatizer(WndbReaderTest.fixture(), MorphyExceptionsTest.fixture());
  }

  private static String one(String token, String tag) {
    return morphy().lemmatize(new String[] {token}, new String[] {tag})[0];
  }

  @ParameterizedTest
  @CsvSource({
      // Irregular forms resolve through the exception lists.
      "mice, NN, mouse",
      "Mice, NNS, mouse",
      "men, NNS, man",
      "ran, VBD, run",
      "running, VBG, run",
      "went, VBD, go",
      "gone, VBN, go",
      "best, RBS, well",
      // Regular detachments, validated against the lexicon.
      "dogs, NNS, dog",
      "boxes, NNS, box",
      "berries, NNS, berry",
      "runs, NNS, run",
      "runs, VBZ, run",
      "walked, VBD, walk",
      "walking, VBG, walk",
      "walks, VBZ, walk",
      "moved, VBD, move",
      "taller, JJR, tall",
      "tallest, JJS, tall",
      "larger, JJR, large",
      // A word that is already a lemma comes back as itself.
      "dog, NN, dog",
      "quickly, RB, quickly",
      // WordNet letter tags are accepted alongside Penn tags.
      "dogs, n, dog",
      "walked, v, walk",
      "taller, a, tall",
      "best, r, well",
  })
  void testLemmatizesToken(String token, String tag, String lemma) {
    assertEquals(lemma, one(token, tag));
  }

  @ParameterizedTest
  @CsvSource({
      // Rule candidates not in the lexicon are rejected, not returned.
      "dogged, VBD",
      "boxes, VBZ",
      "glarbs, NNS",
      // A known word under the wrong part of speech is unknown.
      "walk, NN",
      // Tags outside the mapping yield the unknown marker.
      "dog, DT",
      "dog, XYZ",
      "dogs, ''",
      // Multi-letter closed-class tags beginning with a WordNet letter code are not
      // adjective lookups: AUX was must be unknown, and AUX taller must not detach to tall.
      "was, AUX",
      "taller, AUX",
  })
  void testUnknownYieldsMarker(String token, String tag) {
    assertEquals("O", one(token, tag));
  }

  @Test
  void testExceptionHitsAreReturnedWithoutLexiconValidation() {
    // oxen maps to ox, which the miniature lexicon does not contain; the exception list is
    // authoritative for irregulars, so the lemma is returned anyway.
    assertEquals("ox", one("oxen", "NNS"));
    // better maps to good, also absent from the miniature lexicon.
    assertEquals("good", one("better", "JJR"));
  }

  /**
   * As in WordNet's Morphy, the noun rules skip a word that ends in {@code ss} or has at most
   * two letters: {@code boss} does not also give the genus {@code bos}, and {@code as} does
   * not give the letter {@code a}. Longer plurals still detach, so {@code bosses} gives
   * {@code boss}.
   *
   * @param tempDir The directory receiving the exception lists.
   * @throws IOException Thrown if the fixture cannot be built.
   */
  @Test
  void testNounRulesSkipWordsEndingInSsAndShortWords(@TempDir Path tempDir) throws IOException {
    final MorphyLemmatizer morphy = new MorphyLemmatizer(
        MorphyFixtures.lexicon(new String[] {"boss", "n"}, new String[] {"bos", "n"},
            new String[] {"a", "n"}),
        MorphyFixtures.exceptions(tempDir, "", "", "", ""));
    assertEquals(List.of(List.of("boss"), List.of("O"), List.of("boss")),
        morphy.lemmatize(List.of("boss", "as", "bosses"), List.of("NN", "NNS", "NNS")));
  }

  /**
   * An irregular form that is also a lemma keeps both readings in the list form: {@code lay}
   * is the past of {@code lie} and a verb of its own. The exception comes first, so the array
   * form still returns {@code lie}.
   *
   * @param tempDir The directory receiving the exception lists.
   * @throws IOException Thrown if the fixture cannot be built.
   */
  @Test
  void testListFormKeepsAnIrregularFormThatIsAlsoALemma(@TempDir Path tempDir)
      throws IOException {
    final MorphyLemmatizer morphy = new MorphyLemmatizer(
        MorphyFixtures.lexicon(new String[] {"lie", "v"}, new String[] {"lay", "v"},
            new String[] {"go", "v"}),
        MorphyFixtures.exceptions(tempDir, "", "lay lie\nwent go\n", "", ""));
    assertEquals(List.of(List.of("lie", "lay"), List.of("go")),
        morphy.lemmatize(List.of("lay", "went"), List.of("VBD", "VBD")));
    assertArrayEquals(new String[] {"lie"},
        morphy.lemmatize(new String[] {"lay"}, new String[] {"VBD"}));
  }

  @Test
  void testArrayFormKeepsPositions() {
    final String[] lemmas = morphy().lemmatize(
        new String[] {"The", "mice", "ran", "quickly"},
        new String[] {"DT", "NNS", "VBD", "RB"});
    assertArrayEquals(new String[] {"O", "mouse", "run", "quickly"}, lemmas);
  }

  @Test
  void testListFormReturnsAllCandidates() {
    final List<List<String>> lemmas = morphy().lemmatize(
        List.of("glarbs", "berries", "axes"), List.of("NNS", "NNS", "NNS"));
    assertEquals(List.of("O"), lemmas.get(0));
    assertEquals(List.of("berry"), lemmas.get(1));
    // The fixture noun.exc lists axes with two base forms; both come back, in file order.
    assertEquals(List.of("axis", "ax"), lemmas.get(2));
  }

  @Test
  void testArrayFormReturnsFirstOfSeveralCandidates() {
    // The list form above returns both base forms of axes; the array form keeps only the
    // first, most preferred one.
    assertEquals("axis", one("axes", "NNS"));
  }

  @Test
  void testMatchesWnLmfLexicon() {
    final MorphyLemmatizer lmfMorphy =
        new MorphyLemmatizer(WnLmfReaderTest.fixture(), MorphyExceptionsTest.fixture());
    assertArrayEquals(new String[] {"mouse", "box", "walk", "large", "O"},
        lmfMorphy.lemmatize(
            new String[] {"mice", "boxes", "walking", "larger", "dogged"},
            new String[] {"NNS", "NNS", "VBG", "JJR", "VBD"}));
  }

  /**
   * Maps each tag to at most one part of speech: lemmatizing a word that the fixture has only
   * as a noun, a verb, an adjective and an adverb leaves the word of that part of speech and
   * the unknown marker for the other three.
   *
   * @param tag The tag.
   * @param pos The part of speech the tag maps to, or {@code null} for none.
   */
  @ParameterizedTest
  @CsvSource(nullValues = "none", value = {
      "NNP, NOUN",
      "n, NOUN",
      "VBZ, VERB",
      "v, VERB",
      "JJ, ADJECTIVE",
      "jj, ADJECTIVE",
      "a, ADJECTIVE",
      "s, ADJECTIVE",
      "ADJ, ADJECTIVE",
      "RBR, ADVERB",
      "ADV, ADVERB",
      "r, ADVERB",
      "DT, none",
      "'', none",
      // The letter codes a and s match only as one-letter tags: multi-letter tags beginning
      // with those letters are closed-class or symbol tags, not adjectives.
      "AUX, none",
      "ADP, none",
      "SCONJ, none",
      "SYM, none",
      // Tag sets are ASCII: the long s is not the satellite code although its capital is S.
      "\u017f, none",
      "\u00df, none",
  })
  void testMapsTagToPartOfSpeech(String tag, WordNetPOS pos) {
    final String[] words = {"dog", "walk", "tall", "quickly"};
    final String[] expected = new String[words.length];
    for (final WordNetPOS candidate : WordNetPOS.values()) {
      expected[candidate.ordinal()] =
          candidate == pos ? words[candidate.ordinal()] : MorphyLemmatizer.UNKNOWN_LEMMA;
    }
    assertArrayEquals(expected,
        morphy().lemmatize(words, new String[] {tag, tag, tag, tag}));
  }

  @Test
  void testConstructorRejectsMissingInputs() {
    final MorphyExceptions exceptions = MorphyExceptionsTest.fixture();
    final LexicalKnowledgeBase lexicon = WndbReaderTest.fixture();
    assertEquals("lexicon must not be null", assertThrows(IllegalArgumentException.class,
        () -> new MorphyLemmatizer(null, exceptions)).getMessage());
    assertEquals("exceptions must not be null", assertThrows(IllegalArgumentException.class,
        () -> new MorphyLemmatizer(lexicon, null)).getMessage());
  }

  /**
   * Rejects a missing, mismatched or {@code null}-holding sequence with the parameter name in
   * the message.
   *
   * @param call    The rejected call.
   * @param message The exception message.
   */
  @ParameterizedTest(name = "{1}")
  @MethodSource("invalidSequences")
  void testRejectsInvalidSequences(Executable call, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, call).getMessage());
  }

  /**
   * Supplies the invalid sequence arguments of both lemmatize forms.
   *
   * @return The calls and their messages.
   */
  static Stream<Arguments> invalidSequences() {
    final MorphyLemmatizer morphy = morphy();
    final List<String> withNull = Collections.singletonList(null);
    return Stream.of(
        Arguments.of((Executable) () -> morphy.lemmatize((String[]) null, new String[0]),
            "toks must not be null"),
        Arguments.of((Executable) () -> morphy.lemmatize(new String[0], (String[]) null),
            "tags must not be null"),
        Arguments.of((Executable) () -> morphy.lemmatize(new String[] {"a", "b"},
            new String[] {"NN"}), "toks and tags must have the same length, got 2 and 1"),
        Arguments.of((Executable) () -> morphy.lemmatize(new String[] {null},
            new String[] {"NN"}), "toks must not contain a null element"),
        Arguments.of((Executable) () -> morphy.lemmatize(new String[] {"dog"},
            new String[] {null}), "tags must not contain a null element"),
        Arguments.of((Executable) () -> morphy.lemmatize((List<String>) null, List.of()),
            "toks must not be null"),
        Arguments.of((Executable) () -> morphy.lemmatize(List.of(), (List<String>) null),
            "tags must not be null"),
        Arguments.of((Executable) () -> morphy.lemmatize(List.of("a"), List.of("NN", "NN")),
            "toks and tags must have the same size, got 1 and 2"),
        Arguments.of((Executable) () -> morphy.lemmatize(withNull, List.of("NN")),
            "toks must not contain a null element"),
        Arguments.of((Executable) () -> morphy.lemmatize(List.of("dog"), withNull),
            "tags must not contain a null element"));
  }
}
