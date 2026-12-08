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

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import static opennlp.geo.PlaceProfilesTestSupport.load;

/** Tests profile scores and neighbor rankings at the edges of the numeric range. */
public class PlaceProfilesEdgeCaseTest {

  /**
   * Identical nonzero profiles score one; opposite profiles score minus one.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testIdenticalProfilesScoreOne() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\ta\tb",
        "twin-1\t10\t5",
        "twin-2\t10\t5",
        "other\t2\t9",
        ""));
    Assertions.assertEquals(1.0, profiles.similarity("twin-1", "twin-2"));
    Assertions.assertEquals(profiles.similarity("twin-1", "twin-2"),
        profiles.similarity("twin-1", "twin-1"));
    Assertions.assertEquals(-1.0, profiles.similarity("twin-1", "other"));
  }

  /**
   * Checks perpendicular and opposite profiles in a symmetric table.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testOrthogonalAndOppositeProfilesScoreExactly() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tx\ty",
        "north\t1\t0",
        "south\t-1\t0",
        "east\t0\t1",
        "west\t0\t-1",
        ""));
    Assertions.assertEquals(0.0, profiles.similarity("north", "east"));
    Assertions.assertEquals(0.0, profiles.similarity("north", "west"));
    Assertions.assertEquals(-1.0, profiles.similarity("north", "south"));
    Assertions.assertEquals(1.0, profiles.similarity("north", "north"));
    Assertions.assertEquals(3, profiles.mostSimilar("north", 10).size());
  }

  /**
   * Constant columns produce zero similarity, including self-comparisons.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testZeroVarianceProfilesScoreZeroEvenAgainstThemselves() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\ta\tb",
        "flat-1\t5\t7",
        "flat-2\t5\t7",
        ""));
    Assertions.assertEquals(0.0, profiles.similarity("flat-1", "flat-1"));
    Assertions.assertEquals(0.0, profiles.similarity("flat-1", "flat-2"));
  }

  /**
   * Standardization gives metric columns equal weight despite different units.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testMixedScaleMetricsContributeEqually() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tgiga\ttiny",
        "alpha\t9000000000\t0.875",
        "beta\t1000000000\t0.125",
        "gamma\t5000000000\t0.5",
        ""));
    Assertions.assertEquals(-1.0, profiles.similarity("alpha", "beta"));
    Assertions.assertEquals(0.0, profiles.similarity("alpha", "gamma"));
    Assertions.assertEquals(1.0, profiles.similarity("alpha", "alpha"));
  }

  /**
   * Checks an exact binary midpoint at a large metric magnitude.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testHugeFiniteMagnitudesStandardizeSafely() throws IOException {
    final double unit = Math.scalb(1.0, 500);
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tv",
        "big\t" + (3 * unit),
        "small\t" + unit,
        "mid\t" + (2 * unit),
        ""));
    Assertions.assertEquals(-1.0, profiles.similarity("big", "small"));
    Assertions.assertEquals(0.0, profiles.similarity("big", "mid"));
    Assertions.assertEquals(1.0, profiles.similarity("big", "big"));
  }

  /**
   * Accepts a column whose unscaled sum exceeds the double range.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testColumnWhosePlainSumWouldOverflowStandardizesCorrectly() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tv",
        "x\t1e308",
        "y\t1.5e308",
        ""));
    Assertions.assertEquals(-1.0, profiles.similarity("x", "y"));
    Assertions.assertEquals(1.0, profiles.similarity("x", "x"));
  }

  /**
   * Accepts finite values whose squared deviations exceed the double range.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testMagnitudesBeyondSquaredDoubleRangeStandardizeCorrectly() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tv",
        "a\t3e200",
        "b\t1e200",
        ""));
    Assertions.assertEquals(-1.0, profiles.similarity("a", "b"));
  }

  /**
   * Preserves similarity for small nonzero measurements.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testTinyMagnitudesKeepTheirSignal() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tv",
        "a\t1e-200",
        "b\t3e-200",
        ""));
    Assertions.assertEquals(-1.0, profiles.similarity("a", "b"));
  }

  /**
   * Preserves opposite standardized signs when the raw deviation is subnormal.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testDeviationBelowSubnormalRange() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
            "id\tv",
            "p1\t0", "p2\t0", "p3\t0", "p4\t0",
            "p5\t0", "p6\t0", "p7\t0",
            "p8\t4.9e-324",
            ""));
    Assertions.assertEquals(-1.0, profiles.similarity("p1", "p8"));
    Assertions.assertEquals(1.0, profiles.similarity("p1", "p2"));
  }

  /**
   * Standardizes finite observations with differences exceeding the double range.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testSpreadBeyondDoubleRange() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
            "id\tsmall\thuge",
            "x\t1\t1.7976931348623157e308",
            "y\t2\t-1.7976931348623157e308",
            "z\t3\t-1.7976931348623157e308",
            ""));
    Assertions.assertTrue(Double.isFinite(profiles.similarity("x", "y")));
    Assertions.assertEquals(0.5, profiles.similarity("y", "z"), 1e-12);
  }

  /**
   * Changing a metric's units preserves the pairwise scores within rounding tolerance.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testStandardizationIsScaleInvariantAcrossTheDoubleRange() throws IOException {
    final PlaceProfiles huge = load(String.join("\n",
        "id\tsmall\thuge",
        "x\t1\t1e308",
        "y\t2\t1.5e308",
        "z\t3\t1e308",
        ""));
    final PlaceProfiles rescaled = load(String.join("\n",
        "id\tsmall\thuge",
        "x\t1\t1.0",
        "y\t2\t1.5",
        "z\t3\t1.0",
        ""));
    Assertions.assertEquals(rescaled.similarity("x", "z"), huge.similarity("x", "z"), 1e-12);
    Assertions.assertEquals(rescaled.similarity("x", "y"), huge.similarity("x", "y"), 1e-12);
    Assertions.assertEquals(-0.4999999999999996, huge.similarity("x", "z"), 1e-12);
    Assertions.assertEquals(-0.5000000000000002, huge.similarity("x", "y"), 1e-12);
  }

  /**
   * A constant large-valued column has no effect on similarity.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testConstantColumnOfHugeValuesContributesNothing() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tv\tconstant",
        "a\t1\t1e308",
        "b\t3\t1e308",
        "c\t1e308\t1e308",
        ""));
    Assertions.assertEquals(List.of("v", "constant"), profiles.metrics());
    Assertions.assertEquals(-1.0, Math.signum(profiles.similarity("a", "c")));
  }

  /**
   * Equal scores are ordered by ascending place identifier.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testTiedScoresRankByAscendingIdentifier() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tm1\tm2",
        "query\t4\t1",
        "twin-b\t1\t3",
        "twin-a\t1\t3",
        "far\t9\t9",
        ""));
    final List<PlaceProfiles.Neighbor> neighbors = profiles.mostSimilar("query", 3);
    Assertions.assertEquals(3, neighbors.size());
    Assertions.assertEquals("twin-a", neighbors.get(0).id());
    Assertions.assertEquals("twin-b", neighbors.get(1).id());
    Assertions.assertEquals(neighbors.get(0).similarity(), neighbors.get(1).similarity());
    Assertions.assertEquals(0.29643507578021855, neighbors.get(0).similarity(), 1e-12);
    Assertions.assertEquals("far", neighbors.get(2).id());
    Assertions.assertEquals(-0.6651076860027197, neighbors.get(2).similarity(), 1e-12);
  }

  /**
   * The result limit selects the lowest identifiers when scores are equal.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testTiedTopCountCutKeepsTheLowestIdentifiers() throws IOException {
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tm1\tm2",
        "query\t4\t1",
        "tie-c\t1\t3",
        "tie-a\t1\t3",
        "tie-b\t1\t3",
        ""));
    final List<PlaceProfiles.Neighbor> neighbors = profiles.mostSimilar("query", 2);
    Assertions.assertEquals(List.of("tie-a", "tie-b"),
        List.of(neighbors.get(0).id(), neighbors.get(1).id()));
    Assertions.assertEquals(neighbors.get(0).similarity(), neighbors.get(1).similarity());
  }

  /**
   * Equal scores order identifiers by code point, also at the result limit: an identifier
   * starting with the supplementary ideograph U+20BB7 follows one starting with U+FA11,
   * although its UTF-16 surrogates sort before U+FA11.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testTiedIdentifiersRankByCodePoint() throws IOException {
    final String supplementary = "\uD842\uDFB7-town";
    final String compatibility = "\uFA11-town";
    final PlaceProfiles profiles = load(String.join("\n",
        "id\tm1\tm2",
        "query\t4\t1",
        supplementary + "\t1\t3",
        compatibility + "\t1\t3",
        "far\t9\t9",
        ""));
    Assertions.assertEquals(List.of(compatibility, supplementary, "far"),
        profiles.mostSimilar("query", 3).stream().map(PlaceProfiles.Neighbor::id).toList());
    Assertions.assertEquals(compatibility, profiles.mostSimilar("query", 1).getFirst().id());
  }
}
