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
import java.io.InputStream;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.wordnet.LexicalExpander.Expansion;
import opennlp.wordnet.LexicalExpander.Kind;

import static opennlp.wordnet.ExpansionAssertions.find;

/**
 * Checks the lexical expansion, similarity, and typing examples in {@code wordnet.xml}. The
 * expansion examples use the lexicon of {@link LexicalExpanderTest}, the similarity and typing
 * examples the taxonomy of {@link SynsetSimilarityTest}, and the examples in other scripts
 * {@link UnicodeTaxonomyFixture}.
 */
public class LexicalExpansionUsageExampleTest {

  /** Checks the default synonym and hypernym weights for noun {@code dog}. */
  @Test
  void testExpandDogNoun() {
    final LexicalKnowledgeBase lexicon = LexicalExpanderTest.lexicon();
    final List<Expansion> expansions =
        LexicalExpander.builder(lexicon).build().expand("dog", WordNetPOS.NOUN);

    Assertions.assertEquals(new Expansion("domestic dog", Kind.SYNONYM, 0, 0, 1.0),
        find(expansions, "domestic dog"));
    Assertions.assertEquals(new Expansion("canid", Kind.HYPERNYM, 1, 0, 0.5),
        find(expansions, "canid"));
    Assertions.assertEquals(new Expansion("frank", Kind.SYNONYM, 0, 1, 0.5),
        find(expansions, "frank"));
  }

  /**
   * Checks the configured expansion of the inflected {@code dogs}: Morphy resolves the lemma,
   * which is excluded like the input, the walk goes two hypernym steps up, hyponyms are
   * included, and the cap drops the lowest-ranked term.
   */
  @Test
  void testExpandWithLemmatizerHyponymsAndCap() {
    final LexicalKnowledgeBase lexicon = LexicalExpanderTest.lexicon();
    final MorphyExceptions exceptions = MorphyExceptionsTest.fixture();
    final LexicalExpander wide = LexicalExpander.builder(lexicon)
        .lemmatizer(new MorphyLemmatizer(lexicon, exceptions))
        .hypernymDepth(2)
        .includeHyponyms(true)
        .maxExpansions(6)
        .build();

    Assertions.assertEquals(
        List.of("domestic dog", "frank", "hot dog", "canid", "puppy", "carnivore"),
        wide.expand("dogs", WordNetPOS.NOUN).stream().map(Expansion::term).toList());
  }

  /** Checks the similarity scores shown in the manual. */
  @Test
  void testSynsetSimilarityScores() {
    final SynsetSimilarity similarity = new SynsetSimilarity(SynsetSimilarityTest.taxonomy());
    Assertions.assertEquals(0.5, similarity.path("n6", "n5"), 1e-9);
    Assertions.assertEquals(10.0 / 11.0, similarity.wuPalmer("n5", "n6"), 1e-9);
    Assertions.assertEquals(1.0 / 7.0, similarity.path("n6", "n8"), 1e-9);
    Assertions.assertEquals(Math.log(6.0),
        similarity.leacockChodorow("n6", "n5", 6), 1e-9);
    Assertions.assertEquals(0.0, similarity.path("n6", "n12"), 1e-9);
  }

  /** Checks hypernym typing through direct and instance relations. */
  @Test
  void testHypernymAnchoredTyping() {
    final HypernymTyper typer = new HypernymTyper(SynsetSimilarityTest.taxonomy(),
        Map.of("person", "person", "location", "location"));
    Assertions.assertEquals(Optional.of("person"), typer.type("chemist"));
    Assertions.assertEquals(Optional.of("location"), typer.type("paris"));
    Assertions.assertEquals(Optional.empty(), typer.type("organism"));
  }

  /**
   * Checks expansion and typing in Russian: a query in capitals excludes its own lemma, and a
   * capitalized query reaches the anchor written in lowercase.
   */
  @Test
  void testExpansionAndTypingInOtherScripts() throws IOException {
    final LexicalKnowledgeBase russian;
    try (InputStream inputStream = getClass().getResourceAsStream(
        UnicodeTaxonomyFixture.RESOURCE_NAME)) {
      Assertions.assertNotNull(inputStream);
      russian = WnLmfReader.readResource(inputStream, "unicode-taxonomy-wn-lmf.xml")
          .lexicon("t-ru").orElseThrow().knowledgeBase();
    }

    Assertions.assertEquals(List.of(
            new Expansion("пёс", Kind.SYNONYM, 0, 0, 1.0),
            new Expansion("животное",
                Kind.HYPERNYM, 1, 0, 0.5)),
        LexicalExpander.builder(russian).build()
            .expand("СОБАКА", WordNetPOS.NOUN));

    final HypernymTyper typer = new HypernymTyper(russian,
        Map.of("человек", "person"));
    Assertions.assertEquals(Optional.of("person"),
        typer.type("Химик"));
  }
}
