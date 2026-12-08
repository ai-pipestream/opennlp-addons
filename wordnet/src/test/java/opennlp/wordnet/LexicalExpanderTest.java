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
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.lemmatizer.Lemmatizer;
import opennlp.tools.util.WhitespaceMode;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.tools.wordnet.WordNetRelation;
import opennlp.wordnet.LexicalExpander.Expansion;
import opennlp.wordnet.LexicalExpander.Kind;

import static opennlp.wordnet.ExpansionAssertions.find;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Behavioral tests over a hand-built lexicon whose graph structure is fully controlled: sense
 * ranking, hypernym depth and decay, hyponym opt-in, deduplication, exclusion of the input,
 * cycle termination, and configuration validation.
 */
public class LexicalExpanderTest {

  /** The verb shikaru, to scold, U+53F1 U+308B. */
  private static final String SHIKARU = "\u53f1\u308b";
  /** The Russian noun pyos, dog, with the precomposed yo U+0451. */
  private static final String PYOS = "\u043f\u0451\u0441";
  /** The Russian noun sobaka, dog. */
  private static final String SOBAKA = "\u0441\u043e\u0431\u0430\u043a\u0430";
  /** The Russian noun shavka, mutt. */
  private static final String SHAVKA = "\u0448\u0430\u0432\u043a\u0430";
  /** The Russian noun zhivotnoe, animal. */
  private static final String ZHIVOTNOE = "\u0436\u0438\u0432\u043e\u0442\u043d\u043e\u0435";

  // dog: sense 1 = {dog, domestic dog} -> canid -> carnivore, with hyponym puppy;
  //      sense 2 = {dog, frank, hot dog} -> sausage. The verb sense = {dog, chase}.
  // hot dog: the standalone multiword sense {hot dog, red hot}.
  // alpha <-> beta form a malformed hypernym cycle.
  // poly: four singleton-synonym senses, one more than the default maxSenses of 3.
  // hub: one synset with 24 synonyms, more than the default maxExpansions of 20.
  // swimming: the noun sense {swimming, swim}; swim is also a verb {swim}.
  // U+53F1 U+308B (shikaru, to scold): the verb sense with its supplementary-plane kanji
  // spelling U+20B9F U+308B and its halfwidth katakana spelling U+FF7C U+FF76 U+FF99.
  // sobaka: sense 1 = {sobaka, pyos} -> animal; sense 2 = {sobaka, pyos, shavka} -> animal,
  //      with the yo of pyos written as e and a combining diaeresis.
  // paris: the instance {paris, city of light} of {city, metropolis}.
  // Lookups fold through LemmaFolding, exactly as the readers fold their keys at load time.

  /**
   * {@return the hand-built lexicon described above, also used by
   * {@link LexicalExpansionUsageExampleTest}}
   */
  static LexicalKnowledgeBase lexicon() {
    final Map<String, Synset> synsets = new HashMap<>();
    final Map<String, List<Synset>> senses = new HashMap<>();

    final Synset n1 = new Synset("n1", WordNetPOS.NOUN, List.of("dog", "domestic dog"), "canine",
        Map.of(WordNetRelation.HYPERNYM, List.of("n2"),
            WordNetRelation.HYPONYM, List.of("n4")));
    final Synset n2 = new Synset("n2", WordNetPOS.NOUN, List.of("canid"), "canid family",
        Map.of(WordNetRelation.HYPERNYM, List.of("n3")));
    final Synset n3 = new Synset("n3", WordNetPOS.NOUN, List.of("carnivore"), "meat eater",
        Map.of());
    final Synset n4 = new Synset("n4", WordNetPOS.NOUN, List.of("puppy"), "young dog", Map.of());
    final Synset n5 = new Synset("n5", WordNetPOS.NOUN, List.of("dog", "frank", "hot dog"),
        "sausage in a bun", Map.of(WordNetRelation.HYPERNYM, List.of("n6")));
    final Synset n6 = new Synset("n6", WordNetPOS.NOUN, List.of("sausage"), "ground meat",
        Map.of());
    final Synset v1 = new Synset("v1", WordNetPOS.VERB, List.of("dog", "chase"), "follow",
        Map.of());
    final Synset m1 = new Synset("m1", WordNetPOS.NOUN, List.of("hot dog", "red hot"),
        "grilled sausage", Map.of());
    final Synset c1 = new Synset("c1", WordNetPOS.NOUN, List.of("alpha"), "cycle start",
        Map.of(WordNetRelation.HYPERNYM, List.of("c2")));
    final Synset c2 = new Synset("c2", WordNetPOS.NOUN, List.of("beta"), "cycle end",
        Map.of(WordNetRelation.HYPERNYM, List.of("c1")));
    final Synset p1 = new Synset("p1", WordNetPOS.NOUN, List.of("poly", "poly-one"),
        "first sense", Map.of());
    final Synset p2 = new Synset("p2", WordNetPOS.NOUN, List.of("poly", "poly-two"),
        "second sense", Map.of());
    final Synset p3 = new Synset("p3", WordNetPOS.NOUN, List.of("poly", "poly-three"),
        "third sense", Map.of());
    final Synset p4 = new Synset("p4", WordNetPOS.NOUN, List.of("poly", "poly-four"),
        "fourth sense", Map.of());
    final List<String> hubMembers = new ArrayList<>();
    hubMembers.add("hub");
    for (int i = 1; i <= 24; i++) {
      hubMembers.add(String.format(Locale.ROOT, "spoke%02d", i));
    }
    final Synset b1 = new Synset("b1", WordNetPOS.NOUN, hubMembers, "wide synset", Map.of());
    final Synset s1 = new Synset("s1", WordNetPOS.NOUN, List.of("swimming", "swim"),
        "the act of swimming", Map.of());
    final Synset s2 = new Synset("s2", WordNetPOS.VERB, List.of("swim"),
        "travel through water", Map.of());
    final Synset j1 = new Synset("j1", WordNetPOS.VERB,
        List.of(SHIKARU, "\ud842\udf9f\u308b", "\uff7c\uff76\uff99"), "to scold", Map.of());

    final Synset r1 = new Synset("r1", WordNetPOS.NOUN, List.of(SOBAKA, PYOS), "dog",
        Map.of(WordNetRelation.HYPERNYM, List.of("r3")));
    final Synset r2 = new Synset("r2", WordNetPOS.NOUN,
        List.of(SOBAKA, "\u043f\u0435\u0308\u0441", SHAVKA), "mongrel",
        Map.of(WordNetRelation.HYPERNYM, List.of("r3")));
    final Synset r3 = new Synset("r3", WordNetPOS.NOUN, List.of(ZHIVOTNOE), "animal",
        Map.of());

    final Synset i1 = new Synset("i1", WordNetPOS.NOUN, List.of("paris", "city of light"),
        "capital of France", Map.of(WordNetRelation.INSTANCE_HYPERNYM, List.of("i2")));
    final Synset i2 = new Synset("i2", WordNetPOS.NOUN, List.of("city", "metropolis"),
        "large town", Map.of(WordNetRelation.INSTANCE_HYPONYM, List.of("i1")));

    for (final Synset synset : List.of(n1, n2, n3, n4, n5, n6, v1, m1, c1, c2,
        p1, p2, p3, p4, b1, s1, s2, j1, r1, r2, r3, i1, i2)) {
      synsets.put(synset.id(), synset);
    }
    senses.put("dog|NOUN", List.of(n1, n5));
    senses.put("dog|VERB", List.of(v1));
    senses.put("domestic dog|NOUN", List.of(n1));
    senses.put("hot dog|NOUN", List.of(m1));
    senses.put("alpha|NOUN", List.of(c1));
    senses.put("poly|NOUN", List.of(p1, p2, p3, p4));
    senses.put("hub|NOUN", List.of(b1));
    senses.put("swimming|NOUN", List.of(s1));
    senses.put("swim|NOUN", List.of(s1));
    senses.put("swim|VERB", List.of(s2));
    senses.put(SHIKARU + "|VERB", List.of(j1));
    senses.put(SOBAKA + "|NOUN", List.of(r1, r2));
    senses.put("paris|NOUN", List.of(i1));
    senses.put("city|NOUN", List.of(i2));

    return new LexicalKnowledgeBase() {
      @Override
      public List<Synset> lookup(String lemma, WordNetPOS pos) {
        if (lemma == null || pos == null) {
          throw new IllegalArgumentException("null");
        }
        return senses.getOrDefault(LemmaFolding.fold(lemma) + "|" + pos, List.of());
      }

      @Override
      public Optional<Synset> synset(String synsetId) {
        return Optional.ofNullable(synsets.get(synsetId));
      }
    };
  }

  /**
   * Builds a lemmatizer that maps folded tokens to lemmas and every other token to
   * {@link MorphyLemmatizer#UNKNOWN_LEMMA}, whatever the tag.
   *
   * @param lemmas The lemma of each folded token.
   * @return The lemmatizer.
   */
  private static Lemmatizer lemmatizer(Map<String, String> lemmas) {
    return new Lemmatizer() {
      @Override
      public String[] lemmatize(String[] tokens, String[] tags) {
        final String[] result = new String[tokens.length];
        for (int i = 0; i < tokens.length; i++) {
          result[i] = lemmas.getOrDefault(LemmaFolding.fold(tokens[i]),
              MorphyLemmatizer.UNKNOWN_LEMMA);
        }
        return result;
      }

      @Override
      public List<List<String>> lemmatize(List<String> tokens, List<String> tags) {
        throw new UnsupportedOperationException();
      }
    };
  }

  @Test
  void testSynonymsAndHypernymsWithDefaultConfiguration() {
    final List<Expansion> expansions =
        LexicalExpander.builder(lexicon()).build().expand("dog", WordNetPOS.NOUN);

    final Expansion domesticDog = find(expansions, "domestic dog");
    assertEquals(Kind.SYNONYM, domesticDog.kind());
    assertEquals(1.0, domesticDog.weight());
    assertEquals(0, domesticDog.senseRank());

    final Expansion canid = find(expansions, "canid");
    assertEquals(Kind.HYPERNYM, canid.kind());
    assertEquals(1, canid.depth());
    assertEquals(0.5, canid.weight());

    final Expansion frank = find(expansions, "frank");
    assertEquals(Kind.SYNONYM, frank.kind());
    assertEquals(1, frank.senseRank());
    assertEquals(0.5, frank.weight());

    // Depth 1 by default: the grandparent stays out, and so do hyponyms.
    assertNull(find(expansions, "carnivore"));
    assertNull(find(expansions, "puppy"));
  }

  @Test
  void testUnderscoreInputReachesTheSpaceFoldedLexiconEntry() {
    // The lexicon keys "hot_dog" under its folded form "hot dog". The expander must fold the
    // input the same way, so "hot dog" is excluded as the input itself and cannot displace the
    // other member "red hot" from the capped result.
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .maxExpansions(1).build().expand("hot_dog", WordNetPOS.NOUN);

    assertEquals(List.of(new Expansion("red hot", Kind.SYNONYM, 0, 0, 1.0)), expansions);
  }

  @Test
  void testExcludesInputTerm() {
    for (final Expansion expansion :
        LexicalExpander.builder(lexicon()).build().expand("dog", WordNetPOS.NOUN)) {
      assertFalse(LemmaFolding.fold(expansion.term()).equals("dog"), "got " + expansion);
    }
  }

  @Test
  void testDeeperHypernymWalkDecaysPerStep() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .hypernymDepth(2).build().expand("dog", WordNetPOS.NOUN);

    final Expansion carnivore = find(expansions, "carnivore");
    assertEquals(2, carnivore.depth());
    assertEquals(0.25, carnivore.weight());
  }

  @Test
  void testHyponymsAreOptIn() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .includeHyponyms(true).build().expand("dog", WordNetPOS.NOUN);

    final Expansion puppy = find(expansions, "puppy");
    assertEquals(Kind.HYPONYM, puppy.kind());
    assertEquals(0.5, puppy.weight());
  }

  /** Follows the instance relations like the class relations, up and down. */
  @Test
  void testFollowsInstanceRelations() {
    final LexicalExpander expander =
        LexicalExpander.builder(lexicon()).includeHyponyms(true).build();

    assertEquals(List.of(
            new Expansion("city of light", Kind.SYNONYM, 0, 0, 1.0),
            new Expansion("city", Kind.HYPERNYM, 1, 0, 0.5),
            new Expansion("metropolis", Kind.HYPERNYM, 1, 0, 0.5)),
        expander.expand("paris", WordNetPOS.NOUN));
    assertEquals(List.of(
            new Expansion("metropolis", Kind.SYNONYM, 0, 0, 1.0),
            new Expansion("city of light", Kind.HYPONYM, 1, 0, 0.5),
            new Expansion("paris", Kind.HYPONYM, 1, 0, 0.5)),
        expander.expand("city", WordNetPOS.NOUN));
  }

  @Test
  void testMaxSensesLimitsToTheMostSalient() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .maxSenses(1).build().expand("dog", WordNetPOS.NOUN);

    assertNull(find(expansions, "frank"));
    assertNotNull(find(expansions, "domestic dog"));
  }

  @Test
  void testAllPosExpansionIncludesVerbSynonyms() {
    final List<Expansion> expansions =
        LexicalExpander.builder(lexicon()).build().expand("dog");

    assertNotNull(find(expansions, "chase"));
    assertNotNull(find(expansions, "domestic dog"));
  }

  @Test
  void testCyclicHypernymDataTerminates() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .hypernymDepth(10).build().expand("alpha", WordNetPOS.NOUN);

    final Expansion beta = find(expansions, "beta");
    assertEquals(1, beta.depth());
    // The cycle returns to alpha, which is both visited and excluded from the result.
    assertEquals(1, expansions.size());
  }

  @Test
  void testDeduplicationKeepsTheHighestWeight() {
    // "domestic dog" reaches n1 at rank 0; its synonym "dog" is the only other member and
    // must appear once with the rank-0 weight even though deeper paths could yield it again.
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .hypernymDepth(2).build().expand("domestic dog", WordNetPOS.NOUN);

    final Expansion dog = find(expansions, "dog");
    assertEquals(1.0, dog.weight());
    assertEquals(1, expansions.stream().filter(e -> e.term().equals("dog")).count());
  }

  /**
   * Deduplicates terms through the lexicon's lemma folding: the second sense writes the yo of
   * pyos decomposed, which folds to the first sense's spelling, so pyos appears once with the
   * first sense's weight. The query in capitals is excluded as the input.
   */
  @Test
  void testDeduplicatesCanonicallyEquivalentTerms() {
    assertEquals(List.of(
            new Expansion(PYOS, Kind.SYNONYM, 0, 0, 1.0),
            new Expansion(SHAVKA, Kind.SYNONYM, 0, 1, 0.5),
            new Expansion(ZHIVOTNOE, Kind.HYPERNYM, 1, 0, 0.5)),
        LexicalExpander.builder(lexicon()).build()
            .expand("\u0421\u041e\u0411\u0410\u041a\u0410", WordNetPOS.NOUN));
  }

  @Test
  void testOrderingIsWeightDescendingAndStable() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .hypernymDepth(2).includeHyponyms(true).build().expand("dog", WordNetPOS.NOUN);

    for (int i = 1; i < expansions.size(); i++) {
      assertTrue(expansions.get(i - 1).weight() >= expansions.get(i).weight(),
          "weights must not increase: " + expansions);
    }
    assertEquals(expansions,
        LexicalExpander.builder(lexicon()).hypernymDepth(2).includeHyponyms(true).build()
            .expand("dog", WordNetPOS.NOUN));
  }

  /**
   * Orders terms of equal weight and kind by code point: the halfwidth katakana spelling
   * (U+FF7C) comes before the supplementary-plane kanji spelling (U+20B9F), although its UTF-16
   * code unit is greater than the high surrogate U+D842.
   */
  @Test
  void testOrdersTiedTermsByCodePoint() {
    assertEquals(List.of("\uff7c\uff76\uff99", "\ud842\udf9f\u308b"),
        LexicalExpander.builder(lexicon()).build().expand(SHIKARU, WordNetPOS.VERB).stream()
            .map(Expansion::term).toList());
  }

  @Test
  void testMaxExpansionsCapsAfterRanking() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .hypernymDepth(2).includeHyponyms(true).maxExpansions(2).build()
        .expand("dog", WordNetPOS.NOUN);

    assertEquals(2, expansions.size());
    assertEquals(1.0, expansions.get(0).weight());
  }

  @Test
  void testUnknownTermExpandsToNothing() {
    assertEquals(List.of(),
        LexicalExpander.builder(lexicon()).build().expand("xyzzy", WordNetPOS.NOUN));
  }

  @Test
  void testLemmatizerFallbackExpandsInflectedInput() {
    final LexicalExpander expander = LexicalExpander.builder(lexicon())
        .lemmatizer(lemmatizer(Map.of("dogs", "dog"))).build();

    final List<Expansion> expansions = expander.expand("dogs", WordNetPOS.NOUN);
    // The lemma is the input in another form, so it is excluded like the input itself.
    assertNull(find(expansions, "dog"));
    assertNull(find(expansions, "dogs"));
    final Expansion domesticDog = find(expansions, "domestic dog");
    assertEquals(Kind.SYNONYM, domesticDog.kind());
    assertEquals(1.0, domesticDog.weight());
    assertNotNull(find(expansions, "canid"));

    assertEquals(List.of(), expander.expand("cats", WordNetPOS.NOUN));
  }

  @Test
  void testLemmatizerFallbackExcludesTheLemmaRegardlessOfCase() {
    final LexicalExpander expander = LexicalExpander.builder(lexicon())
        .lemmatizer(lemmatizer(Map.of("dogs", "Dog"))).build();

    final List<Expansion> expansions = expander.expand("DOGS", WordNetPOS.NOUN);
    assertNull(find(expansions, "dog"));
    assertNotNull(find(expansions, "domestic dog"));
  }

  /**
   * Excludes a lemma that one part of speech resolves from the expansions of every part of
   * speech. The verb lemma of {@code swimming} is {@code swim}, which the noun sense
   * {swimming, swim} also lists; it must not come back as a noun synonym just because nouns
   * are expanded before verbs.
   */
  @Test
  void testAllPosExpansionExcludesTheLemmaOfEveryPartOfSpeech() {
    final LexicalExpander expander = LexicalExpander.builder(lexicon())
        .lemmatizer(lemmatizer(Map.of("swimming", "swim"))).build();

    assertEquals(List.of(), expander.expand("swimming", WordNetPOS.VERB));
    assertEquals(List.of(), expander.expand("swimming"));
  }

  @Test
  void testWithoutLemmatizerTheInputTermIsTheOnlyExclusion() {
    final List<Expansion> expansions =
        LexicalExpander.builder(lexicon()).build().expand("domestic dog", WordNetPOS.NOUN);
    assertNull(find(expansions, "domestic dog"));
    final Expansion dog = find(expansions, "dog");
    assertEquals(Kind.SYNONYM, dog.kind());
    assertEquals(1.0, dog.weight());
  }

  /**
   * Verifies the accepting side of the builder boundaries: {@code senseDecay(1.0)} is the
   * closed upper bound of {@code (0, 1]} and keeps later senses at full weight, and
   * {@code hypernymDepth(0)} is the accepted lower bound and disables hypernym expansion
   * without touching synonyms.
   */
  @Test
  void testBoundaryConfigurationsAreAccepted() {
    final List<Expansion> undecayed = LexicalExpander.builder(lexicon())
        .senseDecay(1.0).build().expand("dog", WordNetPOS.NOUN);
    assertEquals(1.0, find(undecayed, "frank").weight());
    assertEquals(1, find(undecayed, "frank").senseRank());

    final List<Expansion> synonymsOnly = LexicalExpander.builder(lexicon())
        .hypernymDepth(0).build().expand("dog", WordNetPOS.NOUN);
    assertNull(find(synonymsOnly, "canid"));
    assertNotNull(find(synonymsOnly, "domestic dog"));
  }

  /**
   * Checks the default {@code maxSenses} of {@code 3} against a lemma with four senses: the
   * third sense still contributes, and the fourth does not.
   */
  @Test
  void testDefaultMaxSensesIsThree() {
    final List<Expansion> expansions =
        LexicalExpander.builder(lexicon()).build().expand("poly", WordNetPOS.NOUN);

    assertEquals(1.0, find(expansions, "poly-one").weight());
    assertEquals(0.25, find(expansions, "poly-three").weight());
    assertNull(find(expansions, "poly-four"));
  }

  /**
   * Checks the default {@code maxExpansions} of {@code 20} against a synset with 24 synonyms:
   * the default build caps the result at 20, and raising the cap shows all 24 were available.
   */
  @Test
  void testDefaultMaxExpansionsIsTwenty() {
    assertEquals(20,
        LexicalExpander.builder(lexicon()).build().expand("hub", WordNetPOS.NOUN).size());
    assertEquals(24, LexicalExpander.builder(lexicon()).maxExpansions(30).build()
        .expand("hub", WordNetPOS.NOUN).size());
  }

  private static Stream<Arguments> invalidArguments() {
    final LexicalExpander.Builder builder = LexicalExpander.builder(lexicon());
    final LexicalExpander expander = builder.build();
    final String blankTerm = "term must not be null or blank";
    final String senseDecay = "senseDecay must be in (0, 1]";
    final String depthDecay = "depthDecay must be in (0, 1]";
    return Stream.of(
        Arguments.of("builder(null)", (Executable) () -> LexicalExpander.builder(null),
            "lexicon must not be null"),
        Arguments.of("lemmatizer(null)", (Executable) () -> builder.lemmatizer(null),
            "lemmatizer must not be null"),
        Arguments.of("maxSenses(0)", (Executable) () -> builder.maxSenses(0),
            "maxSenses must be positive"),
        Arguments.of("hypernymDepth(-1)", (Executable) () -> builder.hypernymDepth(-1),
            "hypernymDepth must not be negative"),
        Arguments.of("maxExpansions(0)", (Executable) () -> builder.maxExpansions(0),
            "maxExpansions must be positive"),
        Arguments.of("senseDecay(0)", (Executable) () -> builder.senseDecay(0), senseDecay),
        Arguments.of("senseDecay(1.5)", (Executable) () -> builder.senseDecay(1.5), senseDecay),
        Arguments.of("senseDecay(NaN)", (Executable) () -> builder.senseDecay(Double.NaN),
            senseDecay),
        Arguments.of("depthDecay(0)", (Executable) () -> builder.depthDecay(0), depthDecay),
        Arguments.of("depthDecay(1.5)", (Executable) () -> builder.depthDecay(1.5), depthDecay),
        Arguments.of("expand(null)", (Executable) () -> expander.expand(null), blankTerm),
        Arguments.of("expand(spaces)", (Executable) () -> expander.expand("  "), blankTerm),
        Arguments.of("expand(ideographic space)",
            (Executable) () -> expander.expand("\u3000"), blankTerm),
        Arguments.of("expand(null, NOUN)",
            (Executable) () -> expander.expand(null, WordNetPOS.NOUN), blankTerm),
        Arguments.of("expand(dog, null)", (Executable) () -> expander.expand("dog", null),
            "pos must not be null"));
  }

  /**
   * Rejects each invalid builder setting and expand argument with its message.
   *
   * @param call    What is called.
   * @param invalid The call with the invalid argument.
   * @param message The expected message.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("invalidArguments")
  void testRejectsInvalidArguments(String call, Executable invalid, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, invalid).getMessage());
  }

  /**
   * Verifies that decay products which underflow to zero are dropped instead of emitted:
   * with the smallest positive depth decay, the first hypernym level keeps the smallest
   * positive weight while the second level underflows to zero and is omitted, and no
   * reported expansion has a weight outside the documented range.
   */
  @Test
  void testUnderflowedWeightsAreDropped() {
    final List<Expansion> expansions = LexicalExpander.builder(lexicon())
        .depthDecay(Double.MIN_VALUE).hypernymDepth(2).maxSenses(1).build()
        .expand("domestic dog", WordNetPOS.NOUN);

    final Expansion canid = find(expansions, "canid");
    assertNotNull(canid);
    assertEquals(Double.MIN_VALUE, canid.weight(), 0.0);
    assertNull(find(expansions, "carnivore"));
    for (final Expansion expansion : expansions) {
      assertTrue(expansion.weight() > 0.0 && expansion.weight() <= 1.0,
          "weight out of (0, 1]: " + expansion);
    }
  }

  private static Stream<Arguments> invalidExpansions() {
    final String blankTerm = "term must not be null or blank";
    final String weight = "weight must be in (0, 1]";
    return Stream.of(
        Arguments.of(null, Kind.SYNONYM, 0, 0, 1.0, blankTerm),
        Arguments.of(" ", Kind.SYNONYM, 0, 0, 1.0, blankTerm),
        Arguments.of("\u2003", Kind.SYNONYM, 0, 0, 1.0, blankTerm),
        Arguments.of("dog", null, 0, 0, 1.0, "kind must not be null"),
        Arguments.of("dog", Kind.SYNONYM, -1, 0, 1.0, "depth must not be negative"),
        Arguments.of("dog", Kind.SYNONYM, 1, 0, 1.0, "depth must be 0 for a synonym"),
        Arguments.of("dog", Kind.HYPERNYM, 0, 0, 1.0, "depth must be positive for a hypernym"),
        Arguments.of("dog", Kind.HYPONYM, 0, 0, 1.0, "depth must be 1 for a hyponym"),
        Arguments.of("dog", Kind.HYPONYM, 2, 0, 1.0, "depth must be 1 for a hyponym"),
        Arguments.of("dog", Kind.SYNONYM, 0, -1, 1.0, "senseRank must not be negative"),
        Arguments.of("dog", Kind.SYNONYM, 0, 0, 0.0, weight),
        Arguments.of("dog", Kind.SYNONYM, 0, 0, 1.5, weight),
        Arguments.of("dog", Kind.SYNONYM, 0, 0, Double.NaN, weight));
  }

  /**
   * Verifies that the {@link Expansion} record rejects every component
   * outside its documented range with an {@link IllegalArgumentException} and its message.
   */
  @ParameterizedTest
  @MethodSource("invalidExpansions")
  void testExpansionValidatesItsComponents(String term, Kind kind, int depth, int senseRank,
                                           double weight, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class,
        () -> new Expansion(term, kind, depth, senseRank, weight)).getMessage());
  }

  /**
   * The blank checks follow the Unicode White_Space property whatever the active
   * {@link WhitespaceMode}: U+0085 (next line) is not whitespace under the legacy
   * definition, but a term made of it is still blank for expand and for the record.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testBlankChecksIgnoreTheWhitespaceMode() {
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      final LexicalExpander expander = LexicalExpander.builder(lexicon()).build();
      assertThrows(IllegalArgumentException.class, () -> expander.expand("\u0085"));
      assertThrows(IllegalArgumentException.class,
          () -> new Expansion("\u0085", Kind.SYNONYM, 0, 0, 1.0));
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  /** Verifies that a fully valid component set is accepted. */
  @Test
  void testExpansionAcceptsValidComponents() {
    final Expansion expansion = new Expansion("dog", Kind.HYPERNYM, 2, 1, 0.25);

    assertEquals("dog", expansion.term());
    assertEquals(Kind.HYPERNYM, expansion.kind());
    assertEquals(2, expansion.depth());
    assertEquals(1, expansion.senseRank());
    assertEquals(0.25, expansion.weight());
  }
}
