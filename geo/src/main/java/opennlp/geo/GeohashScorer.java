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

/**
 * Scores a candidate by how close it lies to the candidates of the document's other
 * mentions. One other mention supports a candidate by its closest candidate: by the share
 * of Geohash prefix they have in common, or by great-circle distance through
 * {@code 1 / (1 + (km / 100)^2)}, taking the higher of the two. The score is the mean support over
 * the other mentions, and 0.5 when there are none.
 *
 * <p>Distances are taken between cell centres, so a precision of 4 (cells about 40 km
 * wide) blurs positions by up to about 20 km.</p>
 */
final class GeohashScorer {

  /** The score without spatial evidence. */
  static final double NEUTRAL = 0.5;

  /** The distance at which distance support falls to 0.5. */
  private static final double KERNEL_SCALE_KM = 100.0;

  /** The mean Earth radius used by the haversine distance. */
  private static final double EARTH_RADIUS_KM = 6371.0088;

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

  /** {@return the Geohash length candidates are encoded with} */
  int precision() {
    return precision;
  }

  /**
   * Scores one candidate against the candidate cells of every mention. A mention with no
   * candidates is skipped, and so is one with several candidates and the same cells as
   * the scored mention, since a repeated name must not support itself.
   *
   * @param mention         The index of the scored candidate's mention.
   * @param hash            The scored candidate's cell.
   * @param hashesByMention The candidate cells of every mention, in mention order.
   * @return The score in {@code [0, 1]}.
   */
  double scoreInContext(int mention, String hash, List<List<String>> hashesByMention) {
    final double[] centre = Geohash.decode(hash);
    final List<String> own = hashesByMention.get(mention);
    int others = 0;
    double support = 0.0;
    for (int j = 0; j < hashesByMention.size(); j++) {
      final List<String> other = hashesByMention.get(j);
      if (j == mention || other.isEmpty() || (other.size() > 1 && other.equals(own))) {
        continue;
      }
      double best = 0.0;
      for (final String candidate : other) {
        best = Math.max(best, support(hash, centre, candidate, Geohash.decode(candidate)));
      }
      others++;
      support += best;
    }
    return mean(others, support);
  }

  /**
   * Computes the support one candidate cell gives another.
   *
   * @param hash        The scored cell.
   * @param centre      Its centre, or {@code null} if it does not decode.
   * @param other       The supporting cell.
   * @param otherCentre Its centre, or {@code null} if it does not decode.
   * @return The higher of the prefix share and the distance kernel.
   */
  double support(String hash, double[] centre, String other, double[] otherCentre) {
    final double prefix =
        (double) Math.min(Geohash.sharedPrefixLength(hash, other), precision) / precision;
    if (centre == null || otherCentre == null) {
      return prefix;
    }
    final double ratio = distanceKm(centre, otherCentre) / KERNEL_SCALE_KM;
    return Math.max(prefix, 1.0 / (1.0 + ratio * ratio));
  }

  /**
   * Averages the best supports of the other mentions.
   *
   * @param others  The number of supporting mentions.
   * @param support The sum of their best supports.
   * @return The mean in {@code [0, 1]}, or {@link #NEUTRAL} without supporting mentions.
   */
  double mean(int others, double support) {
    return others == 0 ? NEUTRAL : Math.clamp(support / others, 0.0, 1.0);
  }

  /**
   * Measures the great-circle distance by the haversine formula.
   *
   * @param a The first latitude and longitude.
   * @param b The second latitude and longitude.
   * @return The distance in kilometres.
   */
  private double distanceKm(double[] a, double[] b) {
    final double sinLat = Math.sin(Math.toRadians(b[0] - a[0]) / 2);
    final double sinLon = Math.sin(Math.toRadians(b[1] - a[1]) / 2);
    final double h = Math.min(1.0, sinLat * sinLat
        + Math.cos(Math.toRadians(a[0])) * Math.cos(Math.toRadians(b[0])) * sinLon * sinLon);
    return 2 * EARTH_RADIUS_KM * Math.asin(Math.sqrt(h));
  }
}
