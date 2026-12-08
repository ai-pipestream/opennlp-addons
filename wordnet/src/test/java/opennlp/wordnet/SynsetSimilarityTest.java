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

import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.tools.wordnet.WordNetRelation;

/**
 * Tests the taxonomy measures against a project-authored miniature taxonomy; no external
 * lexicon data is involved. {@link HypernymTyperTest} shares the same taxonomy.
 */
public class SynsetSimilarityTest {

  /** A tiny in-memory knowledge base over a hand-built noun taxonomy. */
  static final class FixtureKnowledgeBase implements LexicalKnowledgeBase {
    private final Map<String, Synset> byId = new HashMap<>();
    private final Map<String, List<Synset>> byLemma = new HashMap<>();

    void add(String id, String lemma, WordNetRelation relation, String... parents) {
      final Map<WordNetRelation, List<String>> relations = parents.length == 0
          ? Map.of() : Map.of(relation, List.of(parents));
      final Synset synset =
          new Synset(id, WordNetPOS.NOUN, List.of(lemma), "fixture", relations);
      byId.put(id, synset);
      byLemma.computeIfAbsent(lemma, key -> new ArrayList<>()).add(synset);
    }

    @Override
    public List<Synset> lookup(String lemma, WordNetPOS pos) {
      return byLemma.getOrDefault(lemma, List.of());
    }

    @Override
    public Optional<Synset> synset(String synsetId) {
      return Optional.ofNullable(byId.get(synsetId));
    }
  }

  /** {@return the taxonomy used by this test and {@link HypernymTyperTest}} */
  static FixtureKnowledgeBase taxonomy() {
    final FixtureKnowledgeBase kb = new FixtureKnowledgeBase();
    kb.add("n1", "entity", WordNetRelation.HYPERNYM);
    kb.add("n2", "physical", WordNetRelation.HYPERNYM, "n1");
    kb.add("n3", "organism", WordNetRelation.HYPERNYM, "n2");
    kb.add("n4", "person", WordNetRelation.HYPERNYM, "n3");
    kb.add("n5", "scientist", WordNetRelation.HYPERNYM, "n4");
    kb.add("n6", "chemist", WordNetRelation.HYPERNYM, "n5");
    kb.add("n7", "location", WordNetRelation.HYPERNYM, "n2");
    kb.add("n8", "city", WordNetRelation.HYPERNYM, "n7");
    kb.add("n9", "organization", WordNetRelation.HYPERNYM, "n1");
    kb.add("n10", "company", WordNetRelation.HYPERNYM, "n9");
    kb.add("n11", "paris", WordNetRelation.INSTANCE_HYPERNYM, "n8");
    kb.add("n12", "abstract", WordNetRelation.HYPERNYM);
    return kb;
  }

  @Test
  void testPathSimilarity() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    Assertions.assertEquals(1.0, similarity.path("n5", "n5"), 1e-9);
    Assertions.assertEquals(0.5, similarity.path("n6", "n5"), 1e-9);
    // chemist up four to physical, city up two: six edges apart
    Assertions.assertEquals(1.0 / 7.0, similarity.path("n6", "n8"), 1e-9);
    Assertions.assertEquals(0.0, similarity.path("n6", "n12"), 1e-9);
  }

  @Test
  void testWuPalmerRewardsDeepSharedAncestry() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    // scientist and chemist share scientist itself, at node depth five from entity
    Assertions.assertEquals(10.0 / 11.0, similarity.wuPalmer("n5", "n6"), 1e-9);
    final double siblingBranches = similarity.wuPalmer("n6", "n8");
    Assertions.assertTrue(siblingBranches < similarity.wuPalmer("n5", "n6"));
    Assertions.assertTrue(siblingBranches > 0.0);
    Assertions.assertEquals(0.0, similarity.wuPalmer("n6", "n12"), 1e-9);
  }

  @Test
  void testWuPalmerUsesTheLongestRouteToTheTaxonomyRoot() {
    final FixtureKnowledgeBase kb = new FixtureKnowledgeBase();
    kb.add("root", "root", WordNetRelation.HYPERNYM);
    kb.add("middle-1", "middle-1", WordNetRelation.HYPERNYM, "root");
    kb.add("middle-2", "middle-2", WordNetRelation.HYPERNYM, "middle-1");
    kb.add("common", "common", WordNetRelation.HYPERNYM, "root", "middle-2");
    kb.add("left", "left", WordNetRelation.HYPERNYM, "common");
    kb.add("right", "right", WordNetRelation.HYPERNYM, "common");

    final SynsetSimilarity similarity = new SynsetSimilarity(kb);
    Assertions.assertEquals(0.8, similarity.wuPalmer("left", "right"), 1e-9);
  }

  @Test
  void testWuPalmerUsesEachSynsetDepth() {
    final FixtureKnowledgeBase kb = new FixtureKnowledgeBase();
    kb.add("root", "root", WordNetRelation.HYPERNYM);
    kb.add("common", "common", WordNetRelation.HYPERNYM, "root");
    kb.add("right", "right", WordNetRelation.HYPERNYM, "common");
    kb.add("branch-1", "branch-1", WordNetRelation.HYPERNYM, "root");
    kb.add("branch-2", "branch-2", WordNetRelation.HYPERNYM, "branch-1");
    kb.add("branch-3", "branch-3", WordNetRelation.HYPERNYM, "branch-2");
    kb.add("left", "left", WordNetRelation.HYPERNYM, "common", "branch-3");

    final SynsetSimilarity similarity = new SynsetSimilarity(kb);
    Assertions.assertEquals(0.5, similarity.wuPalmer("left", "right"), 1e-9);
  }

  /** Checks that a shared root scores above zero while no shared ancestor scores zero. */
  @Test
  void testWuPalmerDistinguishesRootOnlyAncestryFromNoAncestry() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    final double rootOnly = similarity.wuPalmer("n8", "n10");
    Assertions.assertTrue(rootOnly > 0.0,
        "city and company share entity; expected positive Wu-Palmer, got " + rootOnly);
    Assertions.assertEquals(0.0, similarity.wuPalmer("n6", "n12"), 1e-9);
    Assertions.assertNotEquals(similarity.wuPalmer("n6", "n12"), rootOnly);
  }

  /** Checks that path and Wu-Palmer self-similarity equal one, including at the root. */
  @Test
  void testRootSelfSimilarityFollowsTheFormulas() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    Assertions.assertEquals(1.0, similarity.path("n1", "n1"), 1e-9);
    Assertions.assertEquals(1.0, similarity.wuPalmer("n1", "n1"), 1e-9);
    Assertions.assertEquals(1.0, similarity.wuPalmer("n5", "n5"), 1e-9);
  }

  /** Checks the documented negative result when the supplied taxonomy depth is too small. */
  @Test
  void testLeacockChodorowGoesNegativeWhenDistanceExceedsTheDepthBudget() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    // chemist to city is six edges, so (6 + 1) / (2 * 3) is greater than one
    final double score = similarity.leacockChodorow("n6", "n8", 3);
    Assertions.assertEquals(-Math.log(7.0 / 6.0), score, 1e-9);
    Assertions.assertTrue(score < 0.0);
  }

  @Test
  void testLeacockChodorow() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    Assertions.assertEquals(Math.log(10.0),
        similarity.leacockChodorow("n5", "n6", 10), 1e-9);
    Assertions.assertEquals(0.0, similarity.leacockChodorow("n6", "n12", 10), 1e-9);
  }

  @Test
  void testInstanceHypernymsCountAsEdges() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    Assertions.assertEquals(0.5, similarity.path("n11", "n8"), 1e-9);
  }

  private static Stream<Arguments> invalidArguments() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    final String first = "synsetId must not be null";
    final String second = "otherSynsetId must not be null";
    final String depth = "taxonomyDepth must be positive";
    return Stream.of(
        Arguments.of("constructor", (Executable) () -> new SynsetSimilarity(null),
            "knowledgeBase must not be null"),
        Arguments.of("path, first", (Executable) () -> similarity.path(null, "n1"), first),
        Arguments.of("path, second", (Executable) () -> similarity.path("n1", null), second),
        Arguments.of("wuPalmer, first", (Executable) () -> similarity.wuPalmer(null, "n1"),
            first),
        Arguments.of("wuPalmer, second", (Executable) () -> similarity.wuPalmer("n1", null),
            second),
        Arguments.of("shortestDistance, first",
            (Executable) () -> similarity.shortestDistance(null, "n1"), first),
        Arguments.of("shortestDistance, second",
            (Executable) () -> similarity.shortestDistance("n1", null), second),
        Arguments.of("leacockChodorow, first",
            (Executable) () -> similarity.leacockChodorow(null, "n1", 10), first),
        Arguments.of("leacockChodorow, second",
            (Executable) () -> similarity.leacockChodorow("n1", null, 10), second),
        Arguments.of("leacockChodorow, zero depth",
            (Executable) () -> similarity.leacockChodorow("n5", "n6", 0), depth),
        Arguments.of("leacockChodorow, negative depth",
            (Executable) () -> similarity.leacockChodorow("n5", "n6", -1), depth));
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

  @Test
  void testUnknownSynsetsAreUnrelated() {
    final SynsetSimilarity similarity = new SynsetSimilarity(taxonomy());
    Assertions.assertEquals(-1, similarity.shortestDistance("n5", "missing"));
    Assertions.assertEquals(0.0, similarity.path("n5", "missing"), 1e-9);
    Assertions.assertEquals(0.0, similarity.wuPalmer("n5", "missing"), 1e-9);
    Assertions.assertEquals(0.0, similarity.leacockChodorow("n5", "missing", 10), 1e-9);
    Assertions.assertEquals(-1, similarity.shortestDistance("missing", "missing"));
    Assertions.assertEquals(0.0, similarity.path("missing", "missing"), 1e-9);
    Assertions.assertEquals(0.0, similarity.wuPalmer("missing", "missing"), 1e-9);
    Assertions.assertEquals(0.0,
        similarity.leacockChodorow("missing", "missing", 10), 1e-9);
  }

  @Test
  void testSharedMissingParentDoesNotRelateKnownSynsets() {
    final FixtureKnowledgeBase kb = new FixtureKnowledgeBase();
    kb.add("left", "left", WordNetRelation.HYPERNYM, "missing-parent");
    kb.add("right", "right", WordNetRelation.HYPERNYM, "missing-parent");

    final SynsetSimilarity similarity = new SynsetSimilarity(kb);
    Assertions.assertEquals(-1, similarity.shortestDistance("left", "right"));
    Assertions.assertEquals(0.0, similarity.path("left", "right"), 1e-9);
    Assertions.assertEquals(0.0, similarity.wuPalmer("left", "right"), 1e-9);
  }

  /**
   * Measures depth in a lattice where every synset has two hypernyms, the pair one level up,
   * so the number of routes to a root doubles with each level. The measure must not walk
   * every route.
   */
  @Test
  void testWuPalmerIsLinearInALatticeOfMultipleInheritance() {
    final int levels = 40;
    final FixtureKnowledgeBase kb = new FixtureKnowledgeBase();
    kb.add("a0", "a0", WordNetRelation.HYPERNYM);
    kb.add("b0", "b0", WordNetRelation.HYPERNYM);
    for (int level = 1; level <= levels; level++) {
      final String a = "a" + (level - 1);
      final String b = "b" + (level - 1);
      kb.add("a" + level, "a" + level, WordNetRelation.HYPERNYM, a, b);
      kb.add("b" + level, "b" + level, WordNetRelation.HYPERNYM, a, b);
    }

    final SynsetSimilarity similarity = new SynsetSimilarity(kb);
    // Both synsets sit 41 nodes deep and share the two synsets one level up, 40 nodes deep.
    final double score = Assertions.assertTimeoutPreemptively(Duration.ofSeconds(10),
        () -> similarity.wuPalmer("a" + levels, "b" + levels));
    Assertions.assertEquals(80.0 / 82.0, score, 1e-9);
  }

  /** A hypernym cycle is cut, and the depth does not depend on where the walk entered it. */
  @Test
  void testWuPalmerCutsHypernymCycles() {
    final FixtureKnowledgeBase kb = new FixtureKnowledgeBase();
    kb.add("root", "root", WordNetRelation.HYPERNYM);
    kb.add("x", "x", WordNetRelation.HYPERNYM, "root", "y");
    kb.add("y", "y", WordNetRelation.HYPERNYM, "x");
    kb.add("left", "left", WordNetRelation.HYPERNYM, "x");
    kb.add("right", "right", WordNetRelation.HYPERNYM, "y");

    final SynsetSimilarity similarity = new SynsetSimilarity(kb);
    // y reaches root through x (y, x, root: three nodes) and x through y would loop.
    Assertions.assertEquals(similarity.wuPalmer("right", "left"),
        similarity.wuPalmer("left", "right"), 1e-9);
    Assertions.assertEquals(similarity.wuPalmer("y", "x"), similarity.wuPalmer("x", "y"), 1e-9);
  }
}
