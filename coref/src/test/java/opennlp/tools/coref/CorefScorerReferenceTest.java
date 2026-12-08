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

package opennlp.tools.coref;

import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.coref.CorefScores.Score;

/**
 * Checks {@link CorefScorer} against the test cases that come with the reference
 * coreference scorer of Pradhan et al. (ACL 2014), "Scoring Coreference Partitions of
 * Predicted Mentions: A Reference Implementation", in the
 * <a href="https://github.com/conll/reference-coreference-scorers">
 * conll/reference-coreference-scorers</a> repository. Each case names the reference
 * case it repeats, for example {@code A2}, and gives its key and response as entities of
 * mentions together with the recall, precision and F1 the reference suite expects.
 *
 * <p>A mention is named by its words, so {@code b} is the key mention of the words
 * b1 to b4 and {@code b1-b2} a response mention of only the first two of them. A word
 * that occurs twice is told apart by a number. Metrics the reference suite gives no
 * values for in a case are not checked there. The reference suite rounds the CEAF values
 * to five decimals, so all values are compared with that precision.</p>
 */
public class CorefScorerReferenceTest {

  /** Half a unit in the fifth decimal, the precision of the rounded reference values. */
  private static final double TOLERANCE = 5e-6;

  /** The key of the A cases: one singleton, one entity of two and one of three. */
  private static final List<Set<String>> KEY_A =
      List.of(Set.of("a"), Set.of("b", "c"), Set.of("d", "e", "f"));

  /** The key of the D and E cases: three entities of five, two and five mentions. */
  private static final List<Set<String>> KEY_D = List.of(
      Set.of("t1", "t3", "t5", "t7", "t9"), Set.of("t13", "t15"),
      Set.of("t19", "t21", "t23", "t25", "t27"));

  /** The key of the M cases: the six mentions of the A cases in one entity. */
  private static final List<Set<String>> KEY_M =
      List.of(Set.of("a", "b", "c", "d", "e", "f"));

  /** The key of the N cases: the six mentions of the A cases, each its own entity. */
  private static final List<Set<String>> KEY_N = List.of(Set.of("a"), Set.of("b"),
      Set.of("c"), Set.of("d"), Set.of("e"), Set.of("f"));

  /**
   * Returns a recall, precision and F1 triple in the order of the reference suite.
   */
  private static double[] rpf(double recall, double precision, double f1) {
    return new double[] {recall, precision, f1};
  }

  /** The harmonic mean, as the reference suite writes F1 for some cases. */
  private static double f1(double recall, double precision) {
    return 2 * recall * precision / (recall + precision);
  }

  /**
   * The reference cases: id, key, response, then the MUC, B-cubed, CEAF-m and CEAF-e
   * triples, each {@code null} when the reference suite gives none.
   */
  private static Stream<Arguments> referenceCases() {
    return Stream.of(
        Arguments.of("A1", KEY_A,
            List.of(Set.of("a"), Set.of("b", "c"), Set.of("d", "e", "f")),
            rpf(1, 1, 1), rpf(1, 1, 1), rpf(1, 1, 1), rpf(1, 1, 1)),
        Arguments.of("A2", KEY_A,
            List.of(Set.of("a"), Set.of("d", "e")),
            rpf(1.0 / 3, 1, 0.5), rpf((7.0 / 3) / 6, 1, 14.0 / 25),
            rpf(0.5, 1, 0.66667), rpf(0.6, 0.9, 0.72)),
        Arguments.of("A3", KEY_A,
            List.of(Set.of("a"), Set.of("b", "c", "x"), Set.of("d", "e", "f", "y"),
                Set.of("z")),
            rpf(1, 3.0 / 5, 0.75), rpf(1, (4 + 7.0 / 12) / 9, 110.0 / 163),
            rpf(1, 0.66667, 0.8), rpf(0.88571, 0.66429, 0.75918)),
        Arguments.of("A4", KEY_A,
            List.of(Set.of("a"), Set.of("b", "c", "x"), Set.of("d", "y"), Set.of("x2")),
            rpf(1.0 / 3, 1.0 / 3, 1.0 / 3),
            rpf((3 + 1.0 / 3) / 6, (1 + 4.0 / 3 + 1.0 / 2) / 7,
                f1(5.0 / 9, 17.0 / 42)),
            rpf(0.66667, 0.57143, 0.61538), rpf(0.73333, 0.55, 0.62857)),
        Arguments.of("A5", KEY_A,
            List.of(Set.of("a"), Set.of("b", "b2-b3", "c", "x"), Set.of("d", "y"),
                Set.of("z")),
            rpf(1.0 / 3, 1.0 / 4, 2.0 / 7),
            rpf((3 + 1.0 / 3) / 6, 2.5 / 8, f1(5.0 / 9, 5.0 / 16)),
            rpf(0.66667, 0.5, 0.57143), rpf(0.68889, 0.51667, 0.59048)),
        Arguments.of("A6", KEY_A,
            List.of(Set.of("a"), Set.of("b", "c", "x"), Set.of("d", "y"),
                Set.of("b2-b3", "z")),
            rpf(1.0 / 3, 1.0 / 4, 2.0 / 7),
            rpf((10.0 / 3) / 6, (1 + 4.0 / 3 + 1.0 / 2) / 8, f1(5.0 / 9, 17.0 / 48)),
            rpf(0.66667, 0.5, 0.57143), rpf(0.73333, 0.55, 0.62857)),
        Arguments.of("A10", KEY_A,
            List.of(Set.of("a"), Set.of("b"), Set.of("c"), Set.of("d"), Set.of("e"),
                Set.of("f")),
            rpf(0, 0, 0), rpf(3.0 / 6, 6.0 / 6, 2.0 / 3), null, null),
        Arguments.of("A11", KEY_A,
            List.of(Set.of("a", "b", "c", "d", "e", "f")),
            rpf(3.0 / 3, 3.0 / 5, 6.0 / 8),
            rpf(6.0 / 6, (1.0 / 6 + 2 * 2.0 / 6 + 3 * 3.0 / 6) / 6, 14.0 / 25), null, null),
        Arguments.of("A12", KEY_A,
            List.of(Set.of("a"), Set.of("b1-b2"), Set.of("jnk"), Set.of("c"), Set.of("d"),
                Set.of("e"), Set.of("f1")),
            rpf(0, 0, 0),
            rpf((1 + 1.0 / 2 + 2.0 / 3) / 6, 4.0 / 7, f1(13.0 / 36, 4.0 / 7)), null, null),
        Arguments.of("A13", KEY_A,
            List.of(Set.of("a", "b1-b2", "c", "d", "e", "f1", "jnk")),
            rpf(1.0 / 3, 1.0 / 6, 2.0 / 9),
            rpf((1 + 1.0 / 2 + 2 * 2.0 / 3) / 6, (1.0 / 7 + 1.0 / 7 + 2 * 2.0 / 7) / 7,
                f1(17.0 / 36, 6.0 / 49)), null, null),
        Arguments.of("D1", KEY_D,
            List.of(Set.of("t1", "t3", "t5", "t7", "t9"),
                Set.of("t13", "t15", "t19", "t21", "t23", "t25", "t27")),
            rpf(9.0 / 9, 9.0 / 10, f1(9.0 / 9, 9.0 / 10)),
            rpf(12.0 / 12, 16.0 / 21, f1(12.0 / 12, 16.0 / 21)), null, null),
        Arguments.of("E1", KEY_D,
            List.of(Set.of("t1", "t3", "t5", "t7", "t9", "t19", "t21", "t23", "t25", "t27"),
                Set.of("t13", "t15")),
            rpf(9.0 / 9, 9.0 / 10, f1(9.0 / 9, 9.0 / 10)),
            rpf(1, 7.0 / 12, f1(1, 7.0 / 12)), null, null),
        Arguments.of("F1", List.of(Set.of("t1", "t3", "t5", "t7")),
            List.of(Set.of("t1", "t3"), Set.of("t5", "t7")),
            rpf(2.0 / 3, 2.0 / 2, f1(2.0 / 3, 2.0 / 2)), null, null, null),
        Arguments.of("G1", List.of(Set.of("t1", "t3"), Set.of("t5", "t7")),
            List.of(Set.of("t1", "t3", "t5", "t7")),
            rpf(2.0 / 2, 2.0 / 3, f1(2.0 / 2, 2.0 / 3)), null, null, null),
        Arguments.of("J1", List.of(Set.of("t1", "t3", "t5")),
            List.of(Set.of("t1", "t5")),
            rpf(1.0 / 2, 1.0 / 1, f1(1.0 / 2, 1.0 / 1)), null, null, null),
        Arguments.of("K1", List.of(Set.of("t3", "t5", "t7", "t9", "t13", "t15", "t19")),
            List.of(Set.of("t1", "t3", "t5"), Set.of("t7", "t9", "t11"),
                Set.of("t13", "t15", "t17")),
            rpf(3.0 / 6, 3.0 / 6, 3.0 / 6), null, null, null),
        Arguments.of("L1", List.of(Set.of("t1", "t3", "t5"), Set.of("t7", "t9", "t11", "t13")),
            List.of(Set.of("t1", "t3"), Set.of("t5", "t7"), Set.of("t11", "t13", "t15")),
            rpf(2.0 / 5, 2.0 / 4, f1(2.0 / 5, 2.0 / 4)), null, null, null),
        Arguments.of("M1", KEY_M,
            List.of(Set.of("a", "b", "c", "d", "e", "f")),
            rpf(1, 1, 1), rpf(1, 1, 1), rpf(1, 1, 1), rpf(1, 1, 1)),
        Arguments.of("M2", KEY_M, KEY_N, rpf(0, 0, 0), null, null, null),
        Arguments.of("M5", KEY_M,
            List.of(Set.of("a"), Set.of("b"), Set.of("c"), Set.of("jnk1"), Set.of("jnk2"),
                Set.of("jnk3")),
            rpf(0, 0, 0), null, null, null),
        Arguments.of("N1", KEY_N, KEY_N, rpf(0, 0, 0), null, null, null),
        Arguments.of("N2", KEY_N, KEY_M, rpf(0, 0, 0), null, null, null),
        Arguments.of("N4", KEY_N,
            List.of(Set.of("a"), Set.of("b"), Set.of("c"), Set.of("jnk1"), Set.of("jnk2"),
                Set.of("jnk3")),
            rpf(0, 0, 0), null, null, null));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("referenceCases")
  void testScoresMatchTheReferenceSuite(String id, List<Set<String>> key,
      List<Set<String>> response, double[] muc, double[] bCubed, double[] ceafM,
      double[] ceafE) {
    final CorefScorer scorer = new CorefScorer();
    scorer.add(key, response);
    final CorefScores scores = scorer.scores();

    assertScore(id + " MUC", muc, scores.muc());
    assertScore(id + " B-cubed", bCubed, scores.bCubed());
    assertScore(id + " CEAF-m", ceafM, scores.ceafM());
    assertScore(id + " CEAF-e", ceafE, scores.ceafE());
  }

  private static void assertScore(String metric, double[] expected, Score actual) {
    if (expected == null) {
      return;
    }
    Assertions.assertEquals(expected[0], actual.recall(), TOLERANCE, metric + " recall");
    Assertions.assertEquals(expected[1], actual.precision(), TOLERANCE,
        metric + " precision");
    Assertions.assertEquals(expected[2], actual.f1(), TOLERANCE, metric + " F1");
  }
}
