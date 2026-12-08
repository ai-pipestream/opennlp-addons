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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.geo.GeoPoint;

/**
 * Scores a candidate by how close it lies to the candidates of the document's other
 * mentions. One other mention supports a candidate by its closest candidate: by the share
 * of Geohash prefix they have in common, or by great-circle distance through
 * {@code 1 / (1 + (km / 100)^2)}, taking the higher of the two. The score is the mean support
 * over the other mentions, and {@link EvidenceTally#NEUTRAL} when there are none.
 *
 * <p>A mention with no candidates supports nothing. A mention with the same folded name
 * does not support the scored one, and neither does a mention with several candidates in
 * the same cells, since a repeated or misspelled name must not confirm itself.</p>
 *
 * <p>Distances are taken between cell centres, so a precision of 4 (cells about 40 km
 * wide) blurs positions by up to about 20 km.</p>
 */
final class GeohashScorer {

  /** The distance at which distance support falls to 0.5. */
  private static final double KERNEL_SCALE_KM = 100.0;

  private final int precision;

  /**
   * Initializes the scorer.
   *
   * @param precision The Geohash length candidates are encoded with, from 1 to
   *                  {@value Geohash#MAX_PRECISION}.
   */
  GeohashScorer(int precision) {
    this.precision = precision;
  }

  /**
   * Scores the spatial closeness of every candidate of every mention. Mentions with the
   * same folded name and the same candidate cells skip the same mentions and so get the
   * same scores; the first of them is scored and the rest share its scores.
   *
   * @param candidates The candidates of every mention, in mention order.
   * @param nameIds    The folded name id of every mention; equal names have equal ids.
   * @return The scores in {@code [0, 1]}, by mention and candidate.
   */
  double[][] scores(List<List<GazetteerMatch>> candidates, int[] nameIds) {
    final List<List<String>> cells = new ArrayList<>(candidates.size());
    final Map<String, GeoPoint> centres = new HashMap<>();
    for (final List<GazetteerMatch> matches : candidates) {
      final List<String> mentionCells = new ArrayList<>(matches.size());
      for (final GazetteerMatch match : matches) {
        final String cell = Geohash.encode(match.entry().location(), precision);
        mentionCells.add(cell);
        centres.computeIfAbsent(cell, Geohash::decode);
      }
      cells.add(mentionCells);
    }
    final Map<List<String>, Integer> listIdsByList = new HashMap<>();
    final int[] listIds = new int[cells.size()];
    for (int m = 0; m < cells.size(); m++) {
      listIds[m] = listIdsByList.computeIfAbsent(cells.get(m), unused -> listIdsByList.size());
    }
    final Map<Long, double[]> scoredByGroup = new HashMap<>();
    final double[][] scores = new double[cells.size()][];
    for (int m = 0; m < cells.size(); m++) {
      final long group = ((long) nameIds[m] << Integer.SIZE) | listIds[m];
      final double[] earlier = scoredByGroup.get(group);
      if (earlier != null) {
        scores[m] = earlier;
        continue;
      }
      scores[m] = new double[cells.get(m).size()];
      for (int c = 0; c < scores[m].length; c++) {
        final String cell = cells.get(m).get(c);
        int others = 0;
        double support = 0.0;
        for (int j = 0; j < cells.size(); j++) {
          final List<String> other = cells.get(j);
          if (j == m || other.isEmpty() || nameIds[j] == nameIds[m]
              || (other.size() > 1 && listIds[j] == listIds[m])) {
            continue;
          }
          double best = 0.0;
          for (final String otherCell : other) {
            best = Math.max(best,
                support(cell, centres.get(cell), otherCell, centres.get(otherCell)));
          }
          others++;
          support += best;
        }
        scores[m][c] = others == 0 ? EvidenceTally.NEUTRAL
            : Math.clamp(support / others, 0.0, 1.0);
      }
      scoredByGroup.put(group, scores[m]);
    }
    return scores;
  }

  /**
   * Computes the support one candidate cell gives another.
   *
   * @param cell        The scored cell.
   * @param centre      Its centre.
   * @param other       The supporting cell.
   * @param otherCentre Its centre.
   * @return The higher of the prefix share and the distance kernel.
   */
  private double support(String cell, GeoPoint centre, String other, GeoPoint otherCentre) {
    final double prefix = (double) Geohash.sharedPrefixLength(cell, other) / precision;
    final double ratio = GreatCircle.distanceKm(centre, otherCentre) / KERNEL_SCALE_KM;
    return Math.max(prefix, 1.0 / (1.0 + ratio * ratio));
  }
}
