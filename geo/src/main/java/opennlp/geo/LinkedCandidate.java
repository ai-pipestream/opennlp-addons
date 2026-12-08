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

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.util.ParamChecks;

/**
 * One ranked candidate of a mention, with the combined score and the five scores it was
 * combined from, each in {@code [0, 1]}. A context score of 0.5 means the document gave no
 * evidence either way.
 *
 * @param entry           The candidate place. Must not be {@code null}.
 * @param score           The combined score, by the linker's {@link LinkerWeights}.
 * @param fuzzyScore      The similarity of the mention to the candidate's closest name.
 * @param geohashScore    The closeness to the other mentions' candidates.
 * @param countryScore    The country evidence near the mention.
 * @param provinceScore   The region evidence near the mention.
 * @param populationScore The candidate's log population relative to the most populous
 *                        candidate of the mention.
 * @since 3.0.0
 */
@ThreadSafe
public record LinkedCandidate(GazetteerEntry entry, double score, double fuzzyScore,
    double geohashScore, double countryScore, double provinceScore, double populationScore) {

  /**
   * Creates a candidate.
   *
   * @throws IllegalArgumentException Thrown if {@code entry} is {@code null} or a score is
   *     not in {@code [0, 1]} (including {@code NaN}).
   */
  public LinkedCandidate {
    ParamChecks.requireNonNullArg(entry, "entry");
    final double[] values = {score, fuzzyScore, geohashScore, countryScore, provinceScore,
        populationScore};
    final String[] names = {"score", "fuzzyScore", "geohashScore", "countryScore",
        "provinceScore", "populationScore"};
    for (int i = 0; i < values.length; i++) {
      if (!(values[i] >= 0.0 && values[i] <= 1.0)) {
        throw new IllegalArgumentException(names[i] + " must be in [0, 1], got: " + values[i]);
      }
    }
  }
}
