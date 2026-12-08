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
package opennlp.tools.wordnet;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class SynsetTest {

  private static Synset dog() {
    return new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog", "domestic dog"),
        "a domesticated canid",
        Map.of(WordNetRelation.HYPERNYM, List.of("test-2-n")));
  }

  @Test
  void testComponents() {
    final Synset synset = dog();
    assertEquals("test-1-n", synset.id());
    assertEquals(WordNetPOS.NOUN, synset.pos());
    assertEquals(List.of("dog", "domestic dog"), synset.lemmas());
    assertEquals("a domesticated canid", synset.gloss());
    assertEquals(Map.of(WordNetRelation.HYPERNYM, List.of("test-2-n")), synset.relations());
  }

  @Test
  void testRelatedReturnsTargetsInOrder() {
    final Synset synset = new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), "",
        Map.of(WordNetRelation.HYPONYM, List.of("test-3-n", "test-2-n")));
    assertEquals(List.of("test-3-n", "test-2-n"), synset.related(WordNetRelation.HYPONYM));
  }

  @Test
  void testRelatedIsEmptyForAbsentRelation() {
    assertTrue(dog().related(WordNetRelation.ANTONYM).isEmpty());
  }

  @Test
  void testEmptyGlossAndNoRelationsAreValid() {
    final Synset synset = new Synset("test-9-r", WordNetPOS.ADVERB, List.of("well"), "", Map.of());
    assertEquals("", synset.gloss());
    assertTrue(synset.relations().isEmpty());
  }

  @Test
  void testDefensiveCopies() {
    final List<String> lemmas = new ArrayList<>(List.of("dog"));
    final List<String> targets = new ArrayList<>(List.of("test-2-n"));
    final Map<WordNetRelation, List<String>> relations = new HashMap<>();
    relations.put(WordNetRelation.HYPERNYM, targets);
    final Synset synset = new Synset("test-1-n", WordNetPOS.NOUN, lemmas, "gloss", relations);
    lemmas.add("mutated");
    targets.add("mutated");
    relations.put(WordNetRelation.ANTONYM, List.of("test-3-n"));
    assertEquals(List.of("dog"), synset.lemmas());
    assertEquals(List.of("test-2-n"), synset.related(WordNetRelation.HYPERNYM));
    assertEquals(1, synset.relations().size());
  }

  @Test
  void testReturnedCollectionsAreImmutable() {
    final Synset synset = dog();
    assertThrows(UnsupportedOperationException.class, () -> synset.lemmas().add("x"));
    assertThrows(UnsupportedOperationException.class,
        () -> synset.relations().put(WordNetRelation.ANTONYM, List.of("x")));
    assertThrows(UnsupportedOperationException.class,
        () -> synset.related(WordNetRelation.HYPERNYM).add("x"));
  }

  @Test
  void testAllowsUnlexicalizedSynset() {
    assertTrue(new Synset("test-1-n", WordNetPOS.NOUN, List.of(), "", Map.of())
        .lemmas().isEmpty());
  }

  /**
   * Rejects each invalid component with a message naming it.
   *
   * @param call    The rejected call.
   * @param message The exception message.
   */
  @ParameterizedTest(name = "{1}")
  @MethodSource("invalidComponents")
  void testRejectsInvalidComponent(Executable call, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, call).getMessage());
  }

  /**
   * Supplies one invalid component per call.
   *
   * @return The calls and their messages.
   */
  static Stream<Arguments> invalidComponents() {
    final List<String> nullLemma = new ArrayList<>();
    nullLemma.add(null);
    final Map<WordNetRelation, List<String>> nullKey = new HashMap<>();
    nullKey.put(null, List.of("test-2-n"));
    final Map<WordNetRelation, List<String>> nullTargets = new HashMap<>();
    nullTargets.put(WordNetRelation.HYPERNYM, null);
    return Stream.of(
        invalid(() -> new Synset(null, WordNetPOS.NOUN, List.of("dog"), "", Map.of()),
            "id must not be null or empty"),
        invalid(() -> new Synset("", WordNetPOS.NOUN, List.of("dog"), "", Map.of()),
            "id must not be null or empty"),
        invalid(() -> new Synset("test-1-n", null, List.of("dog"), "", Map.of()),
            "pos must not be null"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, null, "", Map.of()),
            "lemmas must not be null"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, nullLemma, "", Map.of()),
            "lemmas must not contain a null or empty element for synset test-1-n"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of(""), "", Map.of()),
            "lemmas must not contain a null or empty element for synset test-1-n"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), null, Map.of()),
            "gloss must not be null"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), "", null),
            "relations must not be null"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), "", nullKey),
            "relations must not contain a null key for synset test-1-n"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), "", nullTargets),
            "Relation HYPERNYM must map to a non-empty target list for synset test-1-n"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), "",
                Map.of(WordNetRelation.HYPERNYM, List.of())),
            "Relation HYPERNYM must map to a non-empty target list for synset test-1-n"),
        invalid(() -> new Synset("test-1-n", WordNetPOS.NOUN, List.of("dog"), "",
                Map.of(WordNetRelation.HYPERNYM, List.of(""))),
            "Relation HYPERNYM must not contain a null or empty target id for synset test-1-n"),
        invalid(() -> dog().related(null), "relation must not be null"));
  }

  private static Arguments invalid(Executable call, String message) {
    return Arguments.of(call, message);
  }
}
