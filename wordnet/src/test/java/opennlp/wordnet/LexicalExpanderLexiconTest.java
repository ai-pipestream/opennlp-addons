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

import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.wordnet.LexicalExpander.Expansion;
import opennlp.wordnet.LexicalExpander.Kind;

import static opennlp.wordnet.ExpansionAssertions.find;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * Exercises expansion and Morphy lemmatization over the WN-LMF and WNDB fixtures, and
 * expansion in other scripts over {@link UnicodeTaxonomyFixture}.
 */
public class LexicalExpanderLexiconTest {

  // Russian: dog {sobaka, pyos} -> animal, with hyponym puppy.
  private static final String SOBAKA = "\u0441\u043e\u0431\u0430\u043a\u0430";
  private static final String PYOS = "\u043f\u0451\u0441";
  private static final String ZHIVOTNOE = "\u0436\u0438\u0432\u043e\u0442\u043d\u043e\u0435";
  private static final String SHCHENOK = "\u0449\u0435\u043d\u043e\u043a";
  // Greek: dog {skylos, kyon} -> animal, with hyponym puppy.
  private static final String SKYLOS = "\u03c3\u03ba\u03cd\u03bb\u03bf\u03c2";
  private static final String KYON = "\u03ba\u03cd\u03c9\u03bd";
  private static final String ZOO = "\u03b6\u03ce\u03bf";
  private static final String KOUTAVI = "\u03ba\u03bf\u03c5\u03c4\u03ac\u03b2\u03b9";
  // Japanese: hokke {U+29E3D, katakana hokke} -> fish.
  private static final String HOKKE_KANJI = "\ud867\ude3d";
  private static final String HOKKE_KANA = "\u30db\u30c3\u30b1";
  private static final String FISH = "\u9b5a";

  @Test
  void testExpansionOverTheWnLmfLexicon() {
    final LexicalExpander expander =
        LexicalExpander.builder(WnLmfReaderTest.fixture()).build();

    final List<Expansion> expansions = expander.expand("dog", WordNetPOS.NOUN);
    final Expansion domesticDog = find(expansions, "domestic dog");
    assertEquals(Kind.SYNONYM, domesticDog.kind());
    assertEquals(1.0, domesticDog.weight());
    final Expansion canid = find(expansions, "canid");
    assertEquals(Kind.HYPERNYM, canid.kind());
    assertEquals(0.5, canid.weight());
  }

  @Test
  void testExpansionOverTheWndbLexicon() {
    final LexicalExpander expander =
        LexicalExpander.builder(WndbReaderTest.fixture()).build();

    final List<Expansion> expansions = expander.expand("dog", WordNetPOS.NOUN);
    assertNotNull(find(expansions, "domestic dog"), "got " + expansions);
    final Expansion canid = find(expansions, "canid");
    assertEquals(Kind.HYPERNYM, canid.kind());
  }

  @Test
  void testUnderscoreQueryFoldsToTheMultiwordLexiconEntry() {
    // The WNDB index stores "domestic_dog" and the reader indexes it as "domestic dog".
    final List<Expansion> expansions = LexicalExpander.builder(WndbReaderTest.fixture())
        .build().expand("domestic_dog", WordNetPOS.NOUN);

    assertEquals(List.of(
        new Expansion("dog", Kind.SYNONYM, 0, 0, 1.0),
        new Expansion("canid", Kind.HYPERNYM, 1, 0, 0.5)), expansions);
  }

  @Test
  void testReadersAgreeOnExpansions() {
    final List<Expansion> lmf = LexicalExpander.builder(WnLmfReaderTest.fixture())
        .hypernymDepth(2).build().expand("mouse", WordNetPOS.NOUN);
    final List<Expansion> wndb = LexicalExpander.builder(WndbReaderTest.fixture())
        .hypernymDepth(2).build().expand("mouse", WordNetPOS.NOUN);

    assertEquals(
        lmf.stream().map(e -> e.term() + "|" + e.kind() + "|" + e.weight()).toList(),
        wndb.stream().map(e -> e.term() + "|" + e.kind() + "|" + e.weight()).toList());
    assertNotNull(find(lmf, "rodent"), "got " + lmf);
  }

  @Test
  void testMorphyBridgesInflectedInput() {
    final LexicalKnowledgeBase lexicon = WnLmfReaderTest.fixture();
    final LexicalExpander expander = LexicalExpander.builder(lexicon)
        .lemmatizer(new MorphyLemmatizer(lexicon, MorphyExceptionsTest.fixture()))
        .build();

    // A regular inflection resolves by rule, an irregular one by the exception list.
    // The lemma is the input in another form, so it is excluded like the input itself.
    final List<Expansion> dogs = expander.expand("dogs", WordNetPOS.NOUN);
    assertNull(find(dogs, "dog"), "got " + dogs);
    assertEquals(Kind.SYNONYM, find(dogs, "domestic dog").kind());
    assertNotNull(find(dogs, "canid"), "got " + dogs);

    final List<Expansion> mice = expander.expand("mice", WordNetPOS.NOUN);
    assertNull(find(mice, "mouse"), "got " + mice);
    assertNotNull(find(mice, "rodent"), "got " + mice);
  }

  private static Stream<Arguments> otherScripts() {
    final List<Expansion> russian = List.of(
        new Expansion(ZHIVOTNOE, Kind.HYPERNYM, 1, 0, 0.5),
        new Expansion(SHCHENOK, Kind.HYPONYM, 1, 0, 0.5));
    final List<Expansion> greek = List.of(
        new Expansion(ZOO, Kind.HYPERNYM, 1, 0, 0.5),
        new Expansion(KOUTAVI, Kind.HYPONYM, 1, 0, 0.5));
    return Stream.of(
        Arguments.of("Russian, capitals", "t-ru",
            "\u0421\u041e\u0411\u0410\u041a\u0410",
            prepend(new Expansion(PYOS, Kind.SYNONYM, 0, 0, 1.0), russian)),
        Arguments.of("Russian, yo as e and a combining diaeresis", "t-ru",
            "\u043f\u0435\u0308\u0441",
            prepend(new Expansion(SOBAKA, Kind.SYNONYM, 0, 0, 1.0), russian)),
        Arguments.of("Greek, title case", "t-el", "\u039a\u03cd\u03c9\u03bd",
            prepend(new Expansion(SKYLOS, Kind.SYNONYM, 0, 0, 1.0), greek)),
        Arguments.of("Greek, tonos as a combining acute", "t-el",
            "\u03c3\u03ba\u03c5\u0301\u03bb\u03bf\u03c2",
            prepend(new Expansion(KYON, Kind.SYNONYM, 0, 0, 1.0), greek)),
        Arguments.of("Japanese, supplementary-plane kanji", "t-ja", HOKKE_KANJI, List.of(
            new Expansion(HOKKE_KANA, Kind.SYNONYM, 0, 0, 1.0),
            new Expansion(FISH, Kind.HYPERNYM, 1, 0, 0.5))),
        Arguments.of("Japanese, katakana in ideographic spaces", "t-ja",
            "\u3000" + HOKKE_KANA + "\u3000", List.of(
                new Expansion(HOKKE_KANJI, Kind.SYNONYM, 0, 0, 1.0),
                new Expansion(FISH, Kind.HYPERNYM, 1, 0, 0.5))));
  }

  /**
   * Returns a list that starts with one more expansion.
   *
   * @param first The first expansion.
   * @param rest  The expansions after it.
   * @return The joined list.
   */
  private static List<Expansion> prepend(Expansion first, List<Expansion> rest) {
    return Stream.concat(Stream.of(first), rest.stream()).toList();
  }

  /**
   * Expands a query in another script that is spelled differently from the lexicon's lemma.
   * The input is excluded through the lexicon's lemma folding, so a capitalized, decomposed or
   * space-padded query does not come back as its own synonym.
   *
   * @param description What the query varies.
   * @param lexiconId   The lexicon of {@link UnicodeTaxonomyFixture}.
   * @param query       The query.
   * @param expected    The expansions with hyponyms included.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("otherScripts")
  void testExpandsInOtherScripts(String description, String lexiconId, String query,
                                 List<Expansion> expected) {
    assertEquals(expected, LexicalExpander.builder(UnicodeTaxonomyFixture.lexicon(lexiconId))
        .includeHyponyms(true).build().expand(query, WordNetPOS.NOUN));
  }
}
