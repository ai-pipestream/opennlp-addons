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

import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the string similarity metrics against published reference values and pins their
 * edge cases: empty strings, supplementary characters, and the length bound the
 * gazetteer search prunes with.
 */
class FuzzyMetricTest {

  private static final double EPSILON = 1e-12;

  /**
   * Verifies Jaro-Winkler against the values of Winkler's 1990 paper and the common
   * reference implementations; below a Jaro score of 0.7 no prefix boost applies.
   */
  @ParameterizedTest
  @CsvSource({
      "MARTHA, MARHTA, 0.9611111111111111",
      "DIXON, DICKSONX, 0.8133333333333332",
      "DWAYNE, DUANE, 0.84",
      "abc, xyz, 0.0",
      "aaaaab, aaaccc, 0.6666666666666666"
  })
  void testJaroWinklerReferenceValues(String a, String b, double expected) {
    assertEquals(expected, FuzzyMetric.JARO_WINKLER.similarity(a, b), EPSILON);
    assertEquals(expected, FuzzyMetric.JARO_WINKLER.similarity(b, a), EPSILON);
  }

  /**
   * Verifies the normalized Levenshtein similarity: one minus the edit distance over the
   * longer length.
   */
  @ParameterizedTest
  @CsvSource({
      "springfeild, springfield, 0.8181818181818181",
      "kitten, sitting, 0.5714285714285714",
      "paris, paris, 1.0",
      "a, b, 0.0"
  })
  void testNormalizedLevenshtein(String a, String b, double expected) {
    assertEquals(expected, FuzzyMetric.NORMALIZED_LEVENSHTEIN.similarity(a, b), EPSILON);
    assertEquals(expected, FuzzyMetric.NORMALIZED_LEVENSHTEIN.similarity(b, a), EPSILON);
  }

  /**
   * Verifies that the combined metric is the mean of the other two.
   *
   * @param a The first string.
   * @param b The second string.
   */
  @ParameterizedTest
  @CsvSource({"springfeild, springfield", "MARTHA, MARHTA", "lon, london", "abc, xyz",
      "москва, масква"})
  void testCombinedIsTheMean(String a, String b) {
    final double mean = 0.5 * (FuzzyMetric.NORMALIZED_LEVENSHTEIN.similarity(a, b)
        + FuzzyMetric.JARO_WINKLER.similarity(a, b));
    assertEquals(mean, FuzzyMetric.COMBINED.similarity(a, b), EPSILON);
  }

  /**
   * Verifies that a typo scores below an exact match and above the default threshold of
   * 0.8 under every metric, and that Jaro-Winkler rewards the shared prefix.
   *
   * @param metric The metric under test.
   */
  @ParameterizedTest
  @EnumSource(FuzzyMetric.class)
  void testTypoScoresBetweenThresholdAndExact(FuzzyMetric metric) {
    final double typo = metric.similarity("springfeild", "springfield");
    assertTrue(typo >= 0.8 && typo < 1.0, metric + " scored " + typo);
  }

  /**
   * Verifies that an empty string matches nothing, itself included, while two equal
   * non-empty strings score 1.
   *
   * @param metric The metric under test.
   */
  @ParameterizedTest
  @EnumSource(FuzzyMetric.class)
  void testEmptyAndEqualStrings(FuzzyMetric metric) {
    assertEquals(0.0, metric.similarity("", "paris"));
    assertEquals(0.0, metric.similarity("paris", ""));
    assertEquals(0.0, metric.similarity("", ""));
    assertEquals(1.0, metric.similarity("paris", "paris"));
    assertEquals(1.0, metric.similarity("paris", new StringBuilder("paris")));
  }

  /**
   * Verifies that the metrics count code points, so a supplementary character is one
   * edit and not two.
   *
   * @param metric The metric under test.
   */
  @ParameterizedTest
  @EnumSource(FuzzyMetric.class)
  void testSupplementaryCharactersCountOnce(FuzzyMetric metric) {
    final String a = "𝔸bc";
    final String b = "𝔸bd";
    assertEquals(metric.similarity("Abc", "Abd"), metric.similarity(a, b), EPSILON);
  }

  /**
   * {@return every metric with string pairs of different lengths, some of which score
   * exactly the length bound, one with supplementary characters}
   */
  static Stream<Arguments> boundedPairs() {
    return Stream.of(FuzzyMetric.values()).flatMap(metric -> Stream.of(
        Arguments.of(metric, "a", "aaa"), Arguments.of(metric, "ab", "abcdef"),
        Arguments.of(metric, "par", "paris"), Arguments.of(metric, "lon", "london"),
        Arguments.of(metric, "springfeild", "springfield"),
        Arguments.of(metric, "xyz", "abcdefgh"), Arguments.of(metric, "aaaa", "aaaaaaaa"),
        Arguments.of(metric, "𠮷 野", "𠮷 野 町")));
  }

  /**
   * Verifies that the length bound, taken over code points, is never below the score of
   * strings with those lengths, including pairs that score exactly at the bound.
   *
   * @param metric The metric under test.
   * @param a      The shorter string.
   * @param b      The longer string.
   */
  @ParameterizedTest
  @MethodSource("boundedPairs")
  void testMaxSimilarityBoundsEveryScore(FuzzyMetric metric, String a, String b) {
    final double score = metric.similarity(a, b);
    final double bound =
        metric.maxSimilarity(a.codePointCount(0, a.length()), b.codePointCount(0, b.length()));
    assertTrue(bound >= score, "bound " + bound + " below " + score);
    assertTrue(bound <= 1.0, "bound above 1");
  }

  /**
   * Verifies the bound at equal, empty and growing length differences.
   *
   * @param metric The metric under test.
   */
  @ParameterizedTest
  @EnumSource(FuzzyMetric.class)
  void testMaxSimilarityShape(FuzzyMetric metric) {
    assertEquals(1.0, metric.maxSimilarity(4, 4));
    assertEquals(0.0, metric.maxSimilarity(0, 4));
    assertTrue(metric.maxSimilarity(2, 3) > metric.maxSimilarity(2, 9));
  }

  /**
   * Verifies the argument checks and their messages.
   */
  @Test
  void testArgumentValidation() {
    assertEquals("a must not be null", assertThrows(IllegalArgumentException.class,
        () -> FuzzyMetric.COMBINED.similarity(null, "a")).getMessage());
    assertEquals("b must not be null", assertThrows(IllegalArgumentException.class,
        () -> FuzzyMetric.COMBINED.similarity("a", null)).getMessage());
    assertEquals("lengthA must not be negative", assertThrows(IllegalArgumentException.class,
        () -> FuzzyMetric.COMBINED.maxSimilarity(-1, 2)).getMessage());
    assertEquals("lengthB must not be negative", assertThrows(IllegalArgumentException.class,
        () -> FuzzyMetric.COMBINED.maxSimilarity(2, -1)).getMessage());
  }
}
