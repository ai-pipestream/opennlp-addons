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
 * Scores a candidate by how much region evidence near the mention names one of the
 * regions that contain it: a region name in the text, or a region of another mention's
 * candidate. Each piece of evidence weighs {@code weight / (1 + gap / decay)}, where the
 * gap is the number of characters between it and the mention. The score moves from 0.5
 * toward the matching share of the evidence by the evidence's total weight, capped at 1.
 */
final class ProvinceProximity {

  /** The score without region evidence. */
  static final double NEUTRAL = 0.5;

  private final double decay;

  /**
   * Initializes the scorer.
   *
   * @param decay The gap, in characters, at which the weight of evidence drops to 0.5. At least 1.
   */
  ProvinceProximity(double decay) {
    this.decay = decay;
  }

  /** {@return the gap at which the weight of evidence drops to 0.5} */
  double decay() {
    return decay;
  }

  /**
   * A region named by another mention's candidate.
   *
   * @param span       The span of that mention.
   * @param foldedName The folded region name.
   * @param weight     The weight of the evidence before distance decay.
   */
  record Signal(Span span, String foldedName, double weight) {
  }

  /**
   * Scores a candidate's containment.
   *
   * @param mention     The mention span.
   * @param containment The candidate's folded region names.
   * @param signals     The regions of other mentions' candidates.
   * @param words       The document's folded words.
   * @return The score in {@code [0, 1]}; {@link #NEUTRAL} for a candidate without regions
   *     or without evidence.
   */
  double score(Span mention, List<String> containment, Iterable<Signal> signals,
      DocumentWords words) {
    if (containment.isEmpty()) {
      return NEUTRAL;
    }
    double matched = 0.0;
    double total = 0.0;
    for (final Signal signal : signals) {
      if (overlaps(signal.span(), mention)) {
        continue;
      }
      final double weight = signal.weight() / (1.0 + gap(mention, signal.span()) / decay);
      total += weight;
      if (containment.contains(signal.foldedName())) {
        matched += weight;
      }
    }
    for (final String region : containment) {
      for (final Span occurrence : words.occurrences(region)) {
        if (!overlaps(occurrence, mention)) {
          final double weight = 1.0 / (1.0 + gap(mention, occurrence) / decay);
          matched += weight;
          total += weight;
        }
      }
    }
    return lean(matched, total);
  }

  /**
   * Leans the neutral score toward the matching share of the evidence.
   *
   * @param matched The weight of matching evidence.
   * @param total   The weight of all evidence.
   * @return The score in {@code [0, 1]}.
   */
  static double lean(double matched, double total) {
    if (total <= 0.0) {
      return NEUTRAL;
    }
    final double strength = Math.min(total, 1.0);
    return Math.clamp(NEUTRAL + strength * (matched / total - NEUTRAL), 0.0, 1.0);
  }

  /**
   * Tells whether two spans share a character.
   *
   * @param a The first span.
   * @param b The second span.
   * @return {@code true} if they overlap.
   */
  static boolean overlaps(Span a, Span b) {
    return a.getStart() < b.getEnd() && b.getStart() < a.getEnd();
  }

  /**
   * Counts the characters between two spans.
   *
   * @param a The first span.
   * @param b The second span.
   * @return The gap, 0 for touching or overlapping spans.
   */
  static double gap(Span a, Span b) {
    return Math.max(0, Math.max(b.getStart() - a.getEnd(), a.getStart() - b.getEnd()));
  }
}
