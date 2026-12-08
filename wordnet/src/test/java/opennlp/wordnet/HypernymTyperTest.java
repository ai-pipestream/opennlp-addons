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

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.WhitespaceMode;
import opennlp.tools.wordnet.WordNetRelation;

/**
 * Tests {@link HypernymTyper} against the taxonomy from {@link SynsetSimilarityTest}, and in
 * other scripts against {@link UnicodeTaxonomyFixture}.
 */
public class HypernymTyperTest {

  /** The Russian noun chelovek, person. */
  private static final String CHELOVEK = "\u0447\u0435\u043b\u043e\u0432\u0435\u043a";
  /** The Russian noun khimik, chemist. */
  private static final String KHIMIK = "\u0445\u0438\u043c\u0438\u043a";
  private static final String LABEL = "label";

  /**
   * @return A typer over the shared fixture taxonomy with person and location anchors.
   */
  private static HypernymTyper typer() {
    return new HypernymTyper(taxonomy(),
        Map.of("person", "person", "location", "location"));
  }

  /**
   * @return The taxonomy shared with {@link SynsetSimilarityTest}.
   */
  private static SynsetSimilarityTest.FixtureKnowledgeBase taxonomy() {
    return SynsetSimilarityTest.taxonomy();
  }

  @Test
  void testTypesThroughHypernymAndInstanceChains() {
    final HypernymTyper typer = typer();
    Assertions.assertEquals(Optional.of("person"), typer.type("chemist"));
    Assertions.assertEquals(Optional.of("location"), typer.type("paris"));
    Assertions.assertEquals(Optional.of("person"), typer.type("person"));
    Assertions.assertEquals(Optional.of("location"), typer.typeSynset("n8"));
  }

  @Test
  void testUnreachableAnchorsYieldEmpty() {
    final HypernymTyper typer = typer();
    Assertions.assertEquals(Optional.empty(), typer.type("abstract"));
    Assertions.assertEquals(Optional.empty(), typer.type("unknownword"));
    Assertions.assertEquals(Optional.empty(), typer.typeSynset("n12"));
    Assertions.assertEquals(Optional.empty(), typer.typeSynset("missing"));
  }

  @Test
  void testNearestAnchorWins() {
    final Map<String, String> anchors = new LinkedHashMap<>();
    anchors.put("person", "person");
    anchors.put("scientist", "scientist");
    final HypernymTyper typer = new HypernymTyper(taxonomy(), anchors);
    Assertions.assertEquals(Optional.of("scientist"), typer.type("chemist"));
    Assertions.assertEquals(Optional.of("scientist"), typer.type("scientist"));
    // An ancestor of an anchor cannot reach that anchor through an upward relation.
    Assertions.assertEquals(Optional.empty(), typer.type("organism"));
  }

  /**
   * Breaks ties by the walk and the sense order: of two anchors at the same distance the one
   * listed first among the hypernyms wins, of two senses at the same distance the earlier
   * sense wins, and a nearer anchor of a later sense beats a farther one of an earlier sense.
   */
  @Test
  void testTiesGoToTheFirstAnchorReached() {
    final SynsetSimilarityTest.FixtureKnowledgeBase kb =
        new SynsetSimilarityTest.FixtureKnowledgeBase();
    kb.add("a", "a", WordNetRelation.HYPERNYM);
    kb.add("b", "b", WordNetRelation.HYPERNYM);
    kb.add("m", "m", WordNetRelation.HYPERNYM, "a");
    kb.add("ab", "ab", WordNetRelation.HYPERNYM, "a", "b");
    kb.add("ba", "ba", WordNetRelation.HYPERNYM, "b", "a");
    kb.add("y1", "y", WordNetRelation.HYPERNYM, "a");
    kb.add("y2", "y", WordNetRelation.HYPERNYM, "b");
    kb.add("z1", "z", WordNetRelation.HYPERNYM, "m");
    kb.add("z2", "z", WordNetRelation.HYPERNYM, "b");
    final HypernymTyper typer = new HypernymTyper(kb, Map.of("a", "A", "b", "B"));

    Assertions.assertEquals(Optional.of("A"), typer.type("ab"));
    Assertions.assertEquals(Optional.of("B"), typer.type("ba"));
    Assertions.assertEquals(Optional.of("A"), typer.type("y"));
    Assertions.assertEquals(Optional.of("B"), typer.type("z"));
  }

  @Test
  void testConflictingLabelsForTheSameSynsetAreRejected() {
    final Map<String, String> anchors = new LinkedHashMap<>();
    anchors.put("dog", "animal");
    anchors.put("domestic dog", "pet");

    final IllegalArgumentException conflict = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new HypernymTyper(WnLmfReaderTest.fixture(), anchors));
    Assertions.assertEquals(
        "anchor lemmas assign conflicting labels to synset mini-n1: animal and pet",
        conflict.getMessage());
  }

  /**
   * Matches anchors and typed lemmas in other scripts through the lexicon's lemma folding:
   * capitals, decomposed accents and supplementary-plane kanji find the lexicon's lemma.
   *
   * @param description What the anchor or the query varies.
   * @param lexiconId   The lexicon of {@link UnicodeTaxonomyFixture}.
   * @param anchor      The anchor lemma.
   * @param query       The lemma to type, a hyponym of the anchor.
   */
  @ParameterizedTest(name = "{0}")
  @CsvSource(delimiter = '|', value = {
      "Greek anchor in capitals|t-el|'\u03a0\u03a1\u038c\u03a3\u03a9\u03a0\u039f'"
          + "|'\u03c7\u03b7\u03bc\u03b9\u03ba\u03cc\u03c2'",
      "Greek query with the tonos as a combining acute|t-el"
          + "|'\u03c0\u03c1\u03cc\u03c3\u03c9\u03c0\u03bf'"
          + "|'\u03c7\u03b7\u03bc\u03b9\u03ba\u03bf\u0301\u03c2'",
      "Russian anchor fully decomposed|t-ru"
          + "|'\u0443\u0447\u0435\u0308\u043d\u044b\u0438\u0306'"
          + "|'\u0425\u0438\u043c\u0438\u043a'",
      "Russian query with a decomposed yo|t-ru"
          + "|'\u0436\u0438\u0432\u043e\u0442\u043d\u043e\u0435'"
          + "|'\u041f\u0435\u0308\u0441'",
      "Japanese supplementary-plane query|t-ja|'\u9b5a'|'\ud867\ude3d'",
  })
  void testAnchorsMatchThroughTheLexiconFolding(String description, String lexiconId,
                                                String anchor, String query) {
    final HypernymTyper typer =
        new HypernymTyper(UnicodeTaxonomyFixture.lexicon(lexiconId), Map.of(anchor, LABEL));
    Assertions.assertEquals(Optional.of(LABEL), typer.type(query));
  }

  /**
   * Treats anchors that fold to the same lemma as one anchor: the same label twice is
   * accepted, and different labels conflict on the shared synset.
   */
  @Test
  void testAnchorsThatFoldAlikeNameOneAnchor() {
    final Map<String, String> sameLabel = new LinkedHashMap<>();
    sameLabel.put(CHELOVEK, "person");
    sameLabel.put("\u0427\u0435\u043b\u043e\u0432\u0435\u043a", "person");
    Assertions.assertEquals(Optional.of("person"),
        new HypernymTyper(UnicodeTaxonomyFixture.lexicon("t-ru"), sameLabel).type(KHIMIK));

    final Map<String, String> otherLabel = new LinkedHashMap<>();
    otherLabel.put(CHELOVEK, "person");
    otherLabel.put("\u0427\u0415\u041b\u041e\u0412\u0415\u041a", "human");
    final IllegalArgumentException conflict = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new HypernymTyper(UnicodeTaxonomyFixture.lexicon("t-ru"), otherLabel));
    Assertions.assertEquals(
        "anchor lemmas assign conflicting labels to synset t-ru-person: person and human",
        conflict.getMessage());
  }

  /**
   * The blank checks follow the Unicode White_Space property whatever the active
   * {@link WhitespaceMode}: U+0085 (next line) is not whitespace under the legacy
   * definition, but an anchor lemma, a label or a typed lemma made of it is still blank.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testBlankChecksIgnoreTheWhitespaceMode() {
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> new HypernymTyper(taxonomy(), Map.of("\u0085", "person")));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> new HypernymTyper(taxonomy(), Map.of("person", "\u0085")));
      final HypernymTyper typer = new HypernymTyper(taxonomy(), Map.of("person", "person"));
      Assertions.assertThrows(IllegalArgumentException.class, () -> typer.type("\u0085"));
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  private static Stream<Arguments> invalidArguments() {
    final Map<String, String> anchors = Map.of("person", "person");
    final String blankEntry = "anchors must not contain blank entries";
    final String blankLemma = "lemma must not be null or blank";
    final HypernymTyper typer = typer();
    final Map<String, String> nullLabel = new HashMap<>();
    nullLabel.put("person", null);
    return Stream.of(
        Arguments.of("null knowledge base", (Executable) () -> new HypernymTyper(null, anchors),
            "knowledgeBase must not be null"),
        Arguments.of("null anchors", (Executable) () -> new HypernymTyper(taxonomy(), null),
            "anchors must not be null"),
        Arguments.of("no anchors", (Executable) () -> new HypernymTyper(taxonomy(), Map.of()),
            "anchors must not be null or empty"),
        Arguments.of("blank lemma",
            (Executable) () -> new HypernymTyper(taxonomy(), Map.of(" ", "person")), blankEntry),
        Arguments.of("no-break space label",
            (Executable) () -> new HypernymTyper(taxonomy(), Map.of("person", "\u00A0")),
            blankEntry),
        Arguments.of("null label", (Executable) () -> new HypernymTyper(taxonomy(), nullLabel),
            blankEntry),
        Arguments.of("unknown lemma",
            (Executable) () -> new HypernymTyper(taxonomy(), Map.of("notaword", "label")),
            "anchor lemma is unknown to the knowledge base: notaword"),
        Arguments.of("type(null)", (Executable) () -> typer.type(null), blankLemma),
        Arguments.of("type(space)", (Executable) () -> typer.type(" "), blankLemma),
        Arguments.of("type(ideographic space)", (Executable) () -> typer.type("\u3000"),
            blankLemma),
        Arguments.of("typeSynset(null)", (Executable) () -> typer.typeSynset(null),
            "synsetId must not be null"));
  }

  /**
   * Rejects each invalid argument with its message.
   *
   * @param call    What is called.
   * @param invalid The call with the invalid argument.
   * @param message The expected message.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("invalidArguments")
  void testInvalidArguments(String call, Executable invalid, String message) {
    Assertions.assertEquals(message,
        Assertions.assertThrows(IllegalArgumentException.class, invalid).getMessage());
  }
}
