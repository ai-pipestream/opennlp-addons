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
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.WhitespaceMode;

/** Tests {@link HypernymTyper} against the taxonomy from {@link SynsetSimilarityTest}. */
public class HypernymTyperTest {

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
