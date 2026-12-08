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
import opennlp.tools.util.ParamChecks;

/**
 * The relative weights of the five scores {@link GeoEntityLinker} combines. The combined
 * score is the weighted mean of the scores, so only the ratios between weights matter.
 *
 * @param fuzzy      The weight of the name similarity.
 * @param geohash    The weight of the closeness to the other mentions' candidates.
 * @param country    The weight of the country evidence near the mention.
 * @param province   The weight of the region evidence near the mention.
 * @param population The weight of the population prior.
 * @since 3.0.0
 */
@ThreadSafe
public record LinkerWeights(double fuzzy, double geohash, double country, double province,
    double population) {

  /** The default weights: 0.30 fuzzy, 0.20 Geohash, 0.20 country, 0.15 region, 0.15 population. */
  public static final LinkerWeights DEFAULT = new LinkerWeights(0.30, 0.20, 0.20, 0.15, 0.15);

  /**
   * Creates the weights.
   *
   * @throws IllegalArgumentException Thrown if a weight is negative or not finite, or if
   *     every weight is 0.
   */
  public LinkerWeights {
    final double[] all = {fuzzy, geohash, country, province, population};
    final String[] names = {"fuzzy", "geohash", "country", "province", "population"};
    boolean positive = false;
    for (int i = 0; i < all.length; i++) {
      ParamChecks.requireNonNegative(ParamChecks.requireFinite(all[i], names[i]), names[i]);
      positive |= all[i] > 0.0;
    }
    if (!positive) {
      throw new IllegalArgumentException("at least one weight must be positive");
    }
  }

  /**
   * Combines five scores into their weighted mean. The weights are divided by the largest
   * one first, so weights as large as {@link Double#MAX_VALUE} do not overflow.
   *
   * @param fuzzyScore      The name similarity.
   * @param geohashScore    The spatial closeness.
   * @param countryScore    The country evidence.
   * @param provinceScore   The region evidence.
   * @param populationScore The population prior.
   * @return The combined score in {@code [0, 1]}; each score is clamped to {@code [0, 1]}
   *     first.
   */
  double combine(double fuzzyScore, double geohashScore, double countryScore,
      double provinceScore, double populationScore) {
    final double max = Math.max(Math.max(Math.max(fuzzy, geohash), Math.max(country, province)),
        population);
    final double wf = fuzzy / max;
    final double wg = geohash / max;
    final double wc = country / max;
    final double wp = province / max;
    final double wn = population / max;
    final double sum = wf * Math.clamp(fuzzyScore, 0.0, 1.0)
        + wg * Math.clamp(geohashScore, 0.0, 1.0)
        + wc * Math.clamp(countryScore, 0.0, 1.0)
        + wp * Math.clamp(provinceScore, 0.0, 1.0)
        + wn * Math.clamp(populationScore, 0.0, 1.0);
    return Math.clamp(sum / (wf + wg + wc + wp + wn), 0.0, 1.0);
  }
}
