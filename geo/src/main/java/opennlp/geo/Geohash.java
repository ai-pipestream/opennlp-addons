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
 * Encodes points as <a href="http://geohash.org/site/tips.html">Geohash</a> cells: a base-32
 * string that splits the longitude and latitude ranges in two in turn, so points close together
 * usually share a prefix.
 */
final class Geohash {

  /** The base-32 alphabet of the Geohash format: ASCII digits and lowercase letters but a, i, l, o. */
  private static final String ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz";

  /** The longest cell the encoder writes, about 4 cm wide. */
  static final int MAX_PRECISION = 12;

  /** The bits of one character. */
  private static final int BITS_PER_CHAR = 5;

  private Geohash() {
  }

  /**
   * Encodes a point.
   *
   * @param point     The point. Must not be {@code null}.
   * @param precision The number of characters, from 1 to {@value #MAX_PRECISION}.
   * @return The cell containing the point.
   */
  static String encode(GeoPoint point, int precision) {
    double latLow = -90.0;
    double latHigh = 90.0;
    double lonLow = -180.0;
    double lonHigh = 180.0;
    boolean longitude = true;
    final StringBuilder hash = new StringBuilder(precision);
    int bits = 0;
    int digit = 0;
    while (hash.length() < precision) {
      digit <<= 1;
      if (longitude) {
        final double middle = 0.5 * (lonLow + lonHigh);
        if (point.longitude() >= middle) {
          digit |= 1;
          lonLow = middle;
        } else {
          lonHigh = middle;
        }
      } else {
        final double middle = 0.5 * (latLow + latHigh);
        if (point.latitude() >= middle) {
          digit |= 1;
          latLow = middle;
        } else {
          latHigh = middle;
        }
      }
      longitude = !longitude;
      if (++bits == BITS_PER_CHAR) {
        hash.append(ALPHABET.charAt(digit));
        bits = 0;
        digit = 0;
      }
    }
    return hash.toString();
  }

  /**
   * Decodes a cell to its centre.
   *
   * @param hash A cell written by {@link #encode(GeoPoint, int)}. Must not be {@code null}
   *             or empty.
   * @return The centre of the cell.
   * @throws IllegalArgumentException Thrown if {@code hash} is empty or has a character
   *     outside the alphabet.
   */
  static GeoPoint decode(String hash) {
    if (hash.isEmpty()) {
      throw new IllegalArgumentException("hash must not be empty");
    }
    double latLow = -90.0;
    double latHigh = 90.0;
    double lonLow = -180.0;
    double lonHigh = 180.0;
    boolean longitude = true;
    for (int i = 0; i < hash.length(); i++) {
      final int digit = ALPHABET.indexOf(hash.charAt(i));
      if (digit < 0) {
        throw new IllegalArgumentException("hash has a character outside the Geohash alphabet: "
            + hash);
      }
      for (int shift = BITS_PER_CHAR - 1; shift >= 0; shift--) {
        final boolean upper = ((digit >> shift) & 1) == 1;
        if (longitude) {
          final double middle = 0.5 * (lonLow + lonHigh);
          if (upper) {
            lonLow = middle;
          } else {
            lonHigh = middle;
          }
        } else {
          final double middle = 0.5 * (latLow + latHigh);
          if (upper) {
            latLow = middle;
          } else {
            latHigh = middle;
          }
        }
        longitude = !longitude;
      }
    }
    return new GeoPoint(0.5 * (latLow + latHigh), 0.5 * (lonLow + lonHigh));
  }

  /**
   * Counts the leading characters two cells share.
   *
   * @param a The first cell. Must not be {@code null}.
   * @param b The second cell. Must not be {@code null}.
   * @return The length of the common prefix.
   */
  static int sharedPrefixLength(String a, String b) {
    final int limit = Math.min(a.length(), b.length());
    int shared = 0;
    while (shared < limit && a.charAt(shared) == b.charAt(shared)) {
      shared++;
    }
    return shared;
  }
}
