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

import opennlp.tools.geo.GeoPoint;

/**
 * The great-circle distance between two points by the
 * <a href="https://en.wikipedia.org/wiki/Haversine_formula">haversine formula</a>, on a
 * sphere of the mean Earth radius.
 */
final class GreatCircle {

  /** The mean Earth radius, in kilometres. */
  private static final double EARTH_RADIUS_KM = 6371.0;

  private GreatCircle() {
  }

  /**
   * Measures the great-circle distance between two points.
   *
   * @param from The first point.
   * @param to   The second point.
   * @return The distance in kilometres.
   */
  static double distanceKm(GeoPoint from, GeoPoint to) {
    final double latDelta = Math.toRadians(to.latitude() - from.latitude());
    final double lonDelta = Math.toRadians(to.longitude() - from.longitude());
    final double a = Math.sin(latDelta / 2) * Math.sin(latDelta / 2)
        + Math.cos(Math.toRadians(from.latitude())) * Math.cos(Math.toRadians(to.latitude()))
        * Math.sin(lonDelta / 2) * Math.sin(lonDelta / 2);
    final double bounded = Math.min(1.0, Math.max(0.0, a));
    return 2 * EARTH_RADIUS_KM * Math.asin(Math.sqrt(bounded));
  }
}
