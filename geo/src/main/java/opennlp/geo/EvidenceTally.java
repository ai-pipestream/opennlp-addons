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
package opennlp.geo;

import java.util.List;

import opennlp.tools.util.Span;

/**
 * Sums the country or region evidence for one candidate of one mention. Each piece of
 * evidence weighs {@code weight / (1 + gap / decay)}, where the gap is the number of code
 * points between it and the mention. Evidence overlapping the mention or a mention that
 * repeats it is ignored, so a repeated name is no evidence for itself. The
 * score moves from {@link #NEUTRAL} toward the share of the evidence that names the
 * candidate's country or region, by the evidence's total weight capped at 1, so a little
 * evidence moves it a little.
 */
final class EvidenceTally {

  /** The score of a context that gives no evidence either way. */
  static final double NEUTRAL = 0.5;

  private final Span mention;
  private final List<Span> repeats;
  private final double decay;
  private final DocumentWords words;
  private double matched;
  private double total;

  /**
   * Starts an empty tally.
   *
   * @param mention The mention span the evidence is weighed against.
   * @param repeats The spans of the mentions that repeat the mention, the mention among
   *                them.
   * @param decay   The gap, in code points, at which the weight of evidence drops to 0.5.
   * @param words   The words of the document text, which measure the gaps.
   */
  EvidenceTally(Span mention, List<Span> repeats, double decay, DocumentWords words) {
    this.mention = mention;
    this.repeats = repeats;
    this.decay = decay;
    this.words = words;
  }

  /**
   * Adds one piece of evidence, unless it overlaps the mention or a repeat of it.
   *
   * @param evidence The span of the evidence in the text.
   * @param weight   The weight of the evidence before distance decay.
   * @param matches  Whether the evidence names the candidate's country or region.
   */
  void add(Span evidence, double weight, boolean matches) {
    if (!overlapsARepeat(evidence)) {
      final double decayed = weight / (1.0 + words.gap(mention, evidence) / decay);
      total += decayed;
      if (matches) {
        matched += decayed;
      }
    }
  }

  /**
   * Tells whether evidence overlaps the mention or a repeat of it.
   *
   * @param evidence The span of the evidence.
   * @return Whether it intersects one of those mentions.
   */
  private boolean overlapsARepeat(Span evidence) {
    for (final Span span : repeats) {
      if (evidence.intersects(span)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Leans the neutral score toward the matching share of the evidence.
   *
   * @return The score in {@code [0, 1]}; {@link #NEUTRAL} without evidence.
   */
  double score() {
    if (total <= 0.0) {
      return NEUTRAL;
    }
    final double strength = Math.min(total, 1.0);
    return Math.clamp(NEUTRAL + strength * (matched / total - NEUTRAL), 0.0, 1.0);
  }
}
