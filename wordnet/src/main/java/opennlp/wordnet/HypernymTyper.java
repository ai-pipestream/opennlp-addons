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

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.tools.wordnet.WordNetRelation;

/**
 * Types a noun using the nearest caller-defined anchor in its hypernym graph. The caller maps
 * anchor lemmas, such as {@code person}, {@code organization}, or {@code location}, to labels.
 * The nearest anchor wins, so a specific registered concept takes precedence over a general one.
 *
 * <p>Anchors are resolved against the knowledge base at construction and follow its
 * sense inventory: every noun sense of an anchor lemma is anchored. Anchor lemmas and typed
 * lemmas are matched by the knowledge base's {@link LexicalKnowledgeBase#lookup lookup}, so
 * with the readers' lexicons a lemma in capitals, with decomposed accents or in any script
 * finds the same synsets as its lexicon spelling, and two anchor lemmas that fold alike name
 * the same anchor. The walk goes up the hypernym and instance hypernym relations breadth first.
 * Of two anchors at the same distance the one reached first wins, and of two senses at the same
 * distance the earlier sense in the lexicon's order. Words with no sense reaching an anchor get
 * no type.</p>
 *
 * <p>Concurrent use depends on the supplied knowledge base implementation.</p>
 *
 * @since 3.0.0
 */
public final class HypernymTyper {

  /** The relations that lead from a synset to its generalizations. */
  private static final List<WordNetRelation> UPWARD_RELATIONS =
      List.of(WordNetRelation.HYPERNYM, WordNetRelation.INSTANCE_HYPERNYM);

  private static final String ANCHORS = "anchors";

  private final LexicalKnowledgeBase knowledgeBase;
  private final Map<String, String> labelBySynsetId;

  /**
   * Initializes the typer.
   *
   * @param knowledgeBase The knowledge base to walk. Must not be {@code null}.
   * @param anchors The anchor lemmas mapped to the labels they confer, for example
   *                {@code person} to {@code person}. Every lemma is resolved as a noun;
   *                all its senses anchor. Must not be {@code null} or empty, and no
   *                lemma or label may be blank.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null},
   *         {@code anchors} is empty or holds a blank entry, or an anchor lemma is
   *         unknown to the knowledge base, or two anchors assign different labels to the same
   *         synset.
   */
  public HypernymTyper(LexicalKnowledgeBase knowledgeBase, Map<String, String> anchors) {
    this.knowledgeBase = ParamChecks.requireNonNullArg(knowledgeBase, "knowledgeBase");
    ParamChecks.requireNonNullArg(anchors, ANCHORS);
    ParamChecks.requireNonEmpty(anchors.keySet(), ANCHORS);
    final Map<String, String> labels = new LinkedHashMap<>();
    for (final Map.Entry<String, String> anchor : anchors.entrySet()) {
      if (StringUtil.isUnicodeBlank(anchor.getKey())
          || StringUtil.isUnicodeBlank(anchor.getValue())) {
        throw new IllegalArgumentException("anchors must not contain blank entries");
      }
      final List<Synset> senses = knowledgeBase.lookup(anchor.getKey(), WordNetPOS.NOUN);
      if (senses.isEmpty()) {
        throw new IllegalArgumentException(
            "anchor lemma is unknown to the knowledge base: " + anchor.getKey());
      }
      for (final Synset sense : senses) {
        final String previous = labels.putIfAbsent(sense.id(), anchor.getValue());
        if (previous != null && !previous.equals(anchor.getValue())) {
          throw new IllegalArgumentException("anchor lemmas assign conflicting labels to synset "
              + sense.id() + ": " + previous + " and " + anchor.getValue());
        }
      }
    }
    this.labelBySynsetId = Map.copyOf(labels);
  }

  /**
   * Types a noun using the nearest anchor in its hypernym graph.
   *
   * @param lemma The noun lemma to type. Must not be {@code null} or blank.
   * @return The label of the nearest anchor over all senses, or empty when no sense
   *         reaches an anchor.
   * @throws IllegalArgumentException Thrown if {@code lemma} is {@code null} or blank.
   */
  public Optional<String> type(String lemma) {
    ParamChecks.requireNonBlank(lemma, "lemma");
    AnchorHit nearest = null;
    for (final Synset sense : knowledgeBase.lookup(lemma, WordNetPOS.NOUN)) {
      final AnchorHit hit = nearestAnchor(sense.id());
      if (hit != null && (nearest == null || hit.distance() < nearest.distance())) {
        nearest = hit;
      }
    }
    return nearest == null ? Optional.empty() : Optional.of(nearest.label());
  }

  /**
   * Types a synset using the nearest anchor in its hypernym graph.
   *
   * @param synsetId The synset identifier. Must not be {@code null}.
   * @return The nearest anchor's label, or empty when neither the synset nor an ancestor is
   *     anchored.
   * @throws IllegalArgumentException Thrown if {@code synsetId} is {@code null}.
   */
  public Optional<String> typeSynset(String synsetId) {
    ParamChecks.requireNonNullArg(synsetId, "synsetId");
    final AnchorHit hit = nearestAnchor(synsetId);
    return hit == null ? Optional.empty() : Optional.of(hit.label());
  }

  /**
   * Walks up the hypernym graph breadth first to the closest anchored synset. Visiting each
   * synset once bounds the walk even on cyclic data.
   *
   * @param synsetId The synset to start from. Must not be {@code null}.
   * @return The nearest anchored synset's label and distance, or {@code null} when none is
   *     reachable.
   */
  private AnchorHit nearestAnchor(String synsetId) {
    final Deque<String> queue = new ArrayDeque<>();
    final Map<String, Integer> depths = new HashMap<>();
    queue.add(synsetId);
    depths.put(synsetId, 0);
    while (!queue.isEmpty()) {
      final String current = queue.remove();
      final String label = labelBySynsetId.get(current);
      if (label != null) {
        return new AnchorHit(label, depths.get(current));
      }
      final int parentDepth = depths.get(current) + 1;
      for (final WordNetRelation relation : UPWARD_RELATIONS) {
        for (final String parent : knowledgeBase.related(current, relation)) {
          if (depths.putIfAbsent(parent, parentDepth) == null) {
            queue.add(parent);
          }
        }
      }
    }
    return null;
  }

  /**
   * The anchor a walk reached.
   *
   * @param label    The anchor's label.
   * @param distance The number of upward edges from the start synset to the anchor.
   */
  private record AnchorHit(String label, int distance) {
  }
}
