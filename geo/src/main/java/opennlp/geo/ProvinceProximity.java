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
 * candidate. An {@link EvidenceTally} weighs and combines the evidence.
 */
final class ProvinceProximity {

  private final double decay;

  /**
   * Initializes the scorer.
   *
   * @param decay The gap, in code points, at which the weight of evidence drops to 0.5. At
   *              least 1.
   */
  ProvinceProximity(double decay) {
    this.decay = decay;
  }

  /**
   * A region named by a mention's candidate.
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
   * @param repeats     The spans of the mentions that repeat the mention, the mention
   *                    among them; evidence there is left out.
   * @param containment The candidate's folded region names.
   * @param signals     The regions of mentions' candidates.
   * @param words       The document's folded words.
   * @return The score in {@code [0, 1]}; {@link EvidenceTally#NEUTRAL} for a candidate
   *     without regions or without evidence.
   */
  double score(Span mention, List<Span> repeats, List<String> containment,
      Iterable<Signal> signals, DocumentWords words) {
    final EvidenceTally tally = new EvidenceTally(mention, repeats, decay, words);
    if (containment.isEmpty()) {
      return tally.score();
    }
    for (final Signal signal : signals) {
      tally.add(signal.span(), signal.weight(), containment.contains(signal.foldedName()));
    }
    for (final String region : containment) {
      for (final Span occurrence : words.occurrences(region)) {
        tally.add(occurrence, 1.0, true);
      }
    }
    return tally.score();
  }
}
