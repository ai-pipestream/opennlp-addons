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

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.lemmatizer.LemmatizerAnnotator;
import opennlp.tools.util.Span;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.WordNetPOS;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests adding WordNet senses and expansions to a document's tokens. */
class WordNetAnnotatorTest {

  private static final LexicalKnowledgeBase LEXICON = WndbReaderTest.fixture();

  /**
   * Builds a document whose tokens are separated by single spaces.
   *
   * @param words The tokens.
   * @return The document with a token layer.
   */
  private static Document tokens(String... words) {
    final List<Annotation<String>> tokens = new ArrayList<>();
    int start = 0;
    for (final String word : words) {
      tokens.add(new Annotation<>(new Span(start, start + word.length()), word));
      start += word.length() + 1;
    }
    return Document.of(String.join(" ", words)).with(Layers.TOKENS, tokens);
  }

  /**
   * Adds a layer aligned with the document's tokens.
   *
   * @param document The document with tokens.
   * @param key The layer to add.
   * @param values One value per token.
   * @return The document with the layer.
   */
  private static Document aligned(Document document,
      opennlp.tools.document.LayerKey<String> key, String... values) {
    final List<Annotation<String>> tokens = document.get(Layers.TOKENS);
    final List<Annotation<String>> layer = new ArrayList<>();
    for (int i = 0; i < values.length; i++) {
      layer.add(new Annotation<>(tokens.get(i).span(), values[i]));
    }
    return document.with(key, layer);
  }

  /**
   * @param document An annotated document.
   * @return Each sense as {@code lemma/pos/rank@start}.
   */
  private static List<String> senses(Document document) {
    return document.get(WordNetAnnotator.SENSES).stream()
        .map(a -> a.value().lemma() + "/" + a.value().pos() + "/" + a.value().senseRank()
            + "@" + a.span().getStart())
        .toList();
  }

  @Test
  void testAddsSensesAndExpansionsOfMorphyLemmas() {
    final WordNetAnnotator annotator = WordNetAnnotator.builder(LEXICON)
        .lemmatizer(new MorphyLemmatizer(LEXICON, MorphyExceptionsTest.fixture()))
        .expander(LexicalExpander.builder(LEXICON).build())
        .build();
    final Document document = annotator.annotate(
        aligned(tokens("dogs", "ran"), Layers.POS_TAGS, "NNS", "VBD"));

    assertEquals(List.of("dog/NOUN/0@0", "run/VERB/0@5"), senses(document));
    assertEquals(LEXICON.lookup("dog", WordNetPOS.NOUN).get(0),
        document.get(WordNetAnnotator.SENSES).get(0).value().synset());
    final List<String> dogTerms = document.get(WordNetAnnotator.EXPANSIONS).stream()
        .filter(a -> a.span().getStart() == 0).map(a -> a.value().term()).toList();
    assertEquals(LexicalExpander.builder(LEXICON).build().expand("dog", WordNetPOS.NOUN)
        .stream().map(LexicalExpander.Expansion::term).toList(), dogTerms);
    assertTrue(dogTerms.contains("domestic dog"), dogTerms.toString());
  }

  @Test
  void testPrefersTheDocumentLemma() {
    final WordNetAnnotator annotator = WordNetAnnotator.builder(LEXICON).build();
    final Document document = annotator.annotate(aligned(
        aligned(tokens("mice", "dogs"), Layers.POS_TAGS, "NNS", "NNS"),
        LemmatizerAnnotator.LEMMAS, "mouse", "O"));

    // The unknown marker falls back to the token, which has no sense without a lemmatizer.
    assertEquals(List.of("mouse/NOUN/0@0"), senses(document));
  }

  @Test
  void testTriesEveryPartOfSpeechWithoutTags() {
    final WordNetAnnotator annotator = WordNetAnnotator.builder(LEXICON).maxSenses(1).build();
    assertEquals(List.of("run/NOUN/0@0", "run/VERB/0@0"),
        senses(annotator.annotate(tokens("run"))));
  }

  @Test
  void testCapsSensesPerPartOfSpeech() {
    assertEquals(List.of("run/NOUN/0@0", "run/NOUN/1@0"), senses(WordNetAnnotator
        .builder(LEXICON).build()
        .annotate(aligned(tokens("run"), Layers.POS_TAGS, "NN"))));
    assertEquals(List.of("run/NOUN/0@0"), senses(WordNetAnnotator
        .builder(LEXICON).maxSenses(1).build()
        .annotate(aligned(tokens("run"), Layers.POS_TAGS, "NN"))));
  }

  @Test
  void testSkipsTokensWhoseTagHasNoPartOfSpeech() {
    final Document document = WordNetAnnotator.builder(LEXICON).build()
        .annotate(aligned(tokens("the", "dog"), Layers.POS_TAGS, "DT", "NN"));
    assertEquals(List.of("dog/NOUN/0@4"), senses(document));
  }

  /**
   * Skips a token that folds to an empty lemma, such as a run of underscores, so the expander
   * never receives a blank term.
   */
  @Test
  void testSkipsTokensThatFoldToAnEmptyLemma() {
    final WordNetAnnotator annotator = WordNetAnnotator.builder(LEXICON)
        .expander(LexicalExpander.builder(LEXICON).build()).build();
    final Document document = annotator.annotate(tokens("__", "dog"));

    assertEquals(List.of("dog/NOUN/0@3"), senses(document));
    assertTrue(document.get(WordNetAnnotator.EXPANSIONS).stream()
        .allMatch(a -> a.span().getStart() == 3));
  }

  /**
   * Looks tokens in other scripts up through the lexicon's lemma folding: a capitalized
   * Russian token with a decomposed yo is recorded under its lemma in Normalization Form C and
   * expanded, and a supplementary-plane kanji keeps its span in UTF-16 units, so the next
   * token's sense starts where that token starts.
   */
  @Test
  void testAnnotatesTokensInOtherScripts() {
    final LexicalKnowledgeBase russian = UnicodeTaxonomyFixture.lexicon("t-ru");
    final Document dogs = WordNetAnnotator.builder(russian)
        .expander(LexicalExpander.builder(russian).build()).build()
        .annotate(tokens("\u041f\u0435\u0308\u0441", "\u0438",
            "\u0449\u0435\u043d\u043e\u043a"));
    assertEquals(List.of("\u043f\u0451\u0441/NOUN/0@0",
        "\u0449\u0435\u043d\u043e\u043a/NOUN/0@7"), senses(dogs));
    assertEquals(List.of("\u0441\u043e\u0431\u0430\u043a\u0430",
            "\u0436\u0438\u0432\u043e\u0442\u043d\u043e\u0435"),
        dogs.get(WordNetAnnotator.EXPANSIONS).stream()
            .filter(a -> a.span().getStart() == 0).map(a -> a.value().term()).toList());

    final Document fish = WordNetAnnotator.builder(UnicodeTaxonomyFixture.lexicon("t-ja"))
        .build().annotate(tokens("\ud867\ude3d", "\u3068", "\u9b5a"));
    assertEquals(List.of("\ud867\ude3d/NOUN/0@0", "\u9b5a/NOUN/0@5"), senses(fish));
    assertEquals(new Span(0, 2), fish.get(WordNetAnnotator.SENSES).get(0).span());
  }

  @Test
  void testDeclaresItsLayers() {
    final WordNetAnnotator sensesOnly = WordNetAnnotator.builder(LEXICON).build();
    assertEquals(Set.of(Layers.TOKENS), sensesOnly.requires());
    assertEquals(Set.of(WordNetAnnotator.SENSES), sensesOnly.provides());
    assertTrue(sensesOnly.annotate(tokens("dog")).get(WordNetAnnotator.EXPANSIONS).isEmpty());
    final WordNetAnnotator both = WordNetAnnotator.builder(LEXICON)
        .expander(LexicalExpander.builder(LEXICON).build()).build();
    assertEquals(Set.of(WordNetAnnotator.SENSES, WordNetAnnotator.EXPANSIONS), both.provides());
    assertEquals("WordNetAnnotator", both.toString());
  }

  @Test
  void testRejectsInvalidInput() {
    assertEquals("lexicon must not be null", assertThrows(IllegalArgumentException.class,
        () -> WordNetAnnotator.builder(null)).getMessage());
    assertEquals("maxSenses must be positive", assertThrows(IllegalArgumentException.class,
        () -> WordNetAnnotator.builder(LEXICON).maxSenses(0)).getMessage());
    assertEquals("expander must not be null", assertThrows(IllegalArgumentException.class,
        () -> WordNetAnnotator.builder(LEXICON).expander(null)).getMessage());
    assertEquals("lemmatizer must not be null", assertThrows(IllegalArgumentException.class,
        () -> WordNetAnnotator.builder(LEXICON).lemmatizer(null)).getMessage());
    final WordNetAnnotator annotator = WordNetAnnotator.builder(LEXICON).build();
    assertEquals("document lacks the required layer " + Layers.TOKENS,
        assertThrows(IllegalArgumentException.class,
            () -> annotator.annotate(Document.of("dog"))).getMessage());
    final Document misaligned = tokens("dog", "run").with(Layers.POS_TAGS,
        List.of(new Annotation<>(new Span(0, 3), "NN")));
    assertEquals("document needs aligned " + Layers.TOKENS + " and " + Layers.POS_TAGS
        + " layers", assertThrows(IllegalArgumentException.class,
            () -> annotator.annotate(misaligned)).getMessage());
  }
}
