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

package opennlp.tools.geo;

import opennlp.tools.util.ParamChecks;

/**
 * A string similarity in {@code [0, 1]} for matching place names that are misspelled or
 * spelled differently.
 *
 * <p>The metrics compare code points, so a supplementary character counts as one. They
 * compare the strings as given: callers fold case and accents first. An empty string
 * scores 0 against any string, itself included, and two equal non-empty strings score 1.</p>
 *
 * @see <a href="https://en.wikipedia.org/wiki/Levenshtein_distance">Levenshtein distance</a>
 * @see <a href="https://en.wikipedia.org/wiki/Jaro%E2%80%93Winkler_distance">Jaro-Winkler
 *     similarity</a>
 * @since 3.0.0
 */
public enum FuzzyMetric {

  /** The mean of {@link #NORMALIZED_LEVENSHTEIN} and {@link #JARO_WINKLER}. */
  COMBINED {
    @Override
    double score(int[] a, int[] b) {
      return 0.5 * (levenshtein(a, b) + jaroWinkler(a, b));
    }

    @Override
    double bound(int m, int n) {
      return 0.5 * (levenshteinBound(m, n) + jaroWinklerBound(m, n));
    }
  },

  /**
   * One minus the Levenshtein edit distance divided by the length of the longer string.
   */
  NORMALIZED_LEVENSHTEIN {
    @Override
    double score(int[] a, int[] b) {
      return levenshtein(a, b);
    }

    @Override
    double bound(int m, int n) {
      return levenshteinBound(m, n);
    }
  },

  /**
   * The Jaro similarity, raised for a common prefix of up to four code points by a scale
   * of 0.1 when the Jaro similarity is at least 0.7.
   */
  JARO_WINKLER {
    @Override
    double score(int[] a, int[] b) {
      return jaroWinkler(a, b);
    }

    @Override
    double bound(int m, int n) {
      return jaroWinklerBound(m, n);
    }
  };

  /** The weight of each common prefix code point in the Jaro-Winkler boost. */
  private static final double PREFIX_SCALE = 0.1;

  /** The longest common prefix the Jaro-Winkler boost counts. */
  private static final int MAX_PREFIX = 4;

  /** The Jaro similarity below which Jaro-Winkler adds no prefix boost. */
  private static final double BOOST_THRESHOLD = 0.7;

  /** Keeps a computed bound at or above every score despite floating-point rounding. */
  private static final double BOUND_SLACK = 1e-12;

  /**
   * Scores two strings.
   *
   * @param a The first string. Must not be {@code null}.
   * @param b The second string. Must not be {@code null}.
   * @return The similarity in {@code [0, 1]}: 0 when either string is empty, 1 when both
   *     are equal and non-empty.
   * @throws IllegalArgumentException Thrown if {@code a} or {@code b} is {@code null}.
   */
  public double similarity(CharSequence a, CharSequence b) {
    ParamChecks.requireNonNullArg(a, "a");
    ParamChecks.requireNonNullArg(b, "b");
    if (a.isEmpty() || b.isEmpty()) {
      return 0.0;
    }
    if (a.toString().contentEquals(b)) {
      return 1.0;
    }
    return Math.clamp(score(a.codePoints().toArray(), b.codePoints().toArray()), 0.0, 1.0);
  }

  /**
   * Bounds the similarity of strings by their lengths only. A search can skip every
   * candidate with a length that gives a bound below its threshold without scoring it.
   *
   * @param lengthA The length of the first string, in code points. Must not be negative.
   * @param lengthB The length of the second string, in code points. Must not be negative.
   * @return A value in {@code [0, 1]} that no pair of strings with these lengths exceeds:
   *     0 when either length is 0, 1 when the lengths are equal, and falling as the lengths
   *     differ more.
   * @throws IllegalArgumentException Thrown if a length is negative.
   */
  public double maxSimilarity(int lengthA, int lengthB) {
    ParamChecks.requireNonNegative(lengthA, "lengthA");
    ParamChecks.requireNonNegative(lengthB, "lengthB");
    if (lengthA == 0 || lengthB == 0) {
      return 0.0;
    }
    if (lengthA == lengthB) {
      return 1.0;
    }
    return Math.min(1.0, bound(lengthA, lengthB) + BOUND_SLACK);
  }

  /**
   * Scores two non-empty, unequal code point arrays.
   *
   * @param a The first string's code points.
   * @param b The second string's code points.
   * @return The similarity.
   */
  abstract double score(int[] a, int[] b);

  /**
   * Bounds the score of strings of two different positive lengths.
   *
   * @param m The first length.
   * @param n The second length.
   * @return The bound before the rounding slack.
   */
  abstract double bound(int m, int n);

  /**
   * Computes the normalized Levenshtein similarity with two rolling rows.
   *
   * @param a The first string's code points.
   * @param b The second string's code points.
   * @return One minus the edit distance over the longer length.
   */
  private static double levenshtein(int[] a, int[] b) {
    int[] previous = new int[b.length + 1];
    int[] current = new int[b.length + 1];
    for (int j = 0; j <= b.length; j++) {
      previous[j] = j;
    }
    for (int i = 0; i < a.length; i++) {
      current[0] = i + 1;
      for (int j = 0; j < b.length; j++) {
        final int cost = a[i] == b[j] ? 0 : 1;
        current[j + 1] = Math.min(Math.min(previous[j + 1] + 1, current[j] + 1),
            previous[j] + cost);
      }
      final int[] swap = previous;
      previous = current;
      current = swap;
    }
    return 1.0 - (double) previous[b.length] / Math.max(a.length, b.length);
  }

  /**
   * Computes the Jaro similarity: matches within half the longer length, less one, and
   * half the transposed matches.
   *
   * @param a The first string's code points.
   * @param b The second string's code points.
   * @return The Jaro similarity.
   */
  private static double jaro(int[] a, int[] b) {
    final int window = Math.max(0, Math.max(a.length, b.length) / 2 - 1);
    final boolean[] aMatched = new boolean[a.length];
    final boolean[] bMatched = new boolean[b.length];
    int matches = 0;
    for (int i = 0; i < a.length; i++) {
      final int end = Math.min(b.length, i + window + 1);
      for (int j = Math.max(0, i - window); j < end; j++) {
        if (!bMatched[j] && a[i] == b[j]) {
          aMatched[i] = true;
          bMatched[j] = true;
          matches++;
          break;
        }
      }
    }
    if (matches == 0) {
      return 0.0;
    }
    int transpositions = 0;
    int k = 0;
    for (int i = 0; i < a.length; i++) {
      if (aMatched[i]) {
        while (!bMatched[k]) {
          k++;
        }
        if (a[i] != b[k]) {
          transpositions++;
        }
        k++;
      }
    }
    final double m = matches;
    return (m / a.length + m / b.length + (m - transpositions / 2.0) / m) / 3.0;
  }

  /**
   * Computes the Jaro-Winkler similarity.
   *
   * @param a The first string's code points.
   * @param b The second string's code points.
   * @return The Jaro similarity with the common prefix boost.
   */
  private static double jaroWinkler(int[] a, int[] b) {
    final double jaro = jaro(a, b);
    if (jaro < BOOST_THRESHOLD) {
      return jaro;
    }
    final int limit = Math.min(MAX_PREFIX, Math.min(a.length, b.length));
    int prefix = 0;
    while (prefix < limit && a[prefix] == b[prefix]) {
      prefix++;
    }
    return Math.min(1.0, jaro + prefix * PREFIX_SCALE * (1.0 - jaro));
  }

  /**
   * Bounds the normalized Levenshtein similarity: at least the length difference must be
   * inserted.
   *
   * @param m The first length.
   * @param n The second length.
   * @return The bound.
   */
  private static double levenshteinBound(int m, int n) {
    return (double) Math.min(m, n) / Math.max(m, n);
  }

  /**
   * Bounds the Jaro-Winkler similarity: at most the shorter length can match, with no
   * transposition and the full prefix boost.
   *
   * @param m The first length.
   * @param n The second length.
   * @return The bound.
   */
  private static double jaroWinklerBound(int m, int n) {
    final double shorter = Math.min(m, n);
    final double jaro = (shorter / m + shorter / n + 1.0) / 3.0;
    return jaro < BOOST_THRESHOLD ? jaro
        : Math.min(1.0, jaro + MAX_PREFIX * PREFIX_SCALE * (1.0 - jaro));
  }
}
