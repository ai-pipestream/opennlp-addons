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
import java.io.InputStream;
import java.nio.file.Path;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;

import static opennlp.geo.PlaceProfilesTestSupport.load;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests the query methods and the result record of {@link PlaceProfiles}. */
public class PlaceProfilesTest {

  /** The message for a query naming a place the table does not list. */
  private static final String UNLISTED = "the table does not list place: atlantis";

  private static PlaceProfiles profiles;

  /**
   * Loads a compass table whose identifiers are plain ASCII.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @BeforeAll
  static void loadProfiles() throws IOException {
    profiles = load("id\tx\ty\nnorth\t1\t0\nsouth\t-1\t0\neast\t0\t1\nwest\t0\t-1\n");
  }

  /**
   * Asserts that a call is rejected with an argument exception and the given message.
   *
   * @param message The expected message.
   * @param call The rejected call.
   */
  private void assertRejected(String message, Executable call) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, call).getMessage());
  }

  /** Rejects null sources at both entry points. */
  @Test
  void testNullSources() {
    assertRejected("table must not be null", () -> PlaceProfiles.load((Path) null));
    assertRejected("tableStream must not be null",
        () -> PlaceProfiles.load((InputStream) null));
  }

  /** Rejects null identifiers in every query. */
  @Test
  void testNullIdentifiers() {
    assertRejected("id must not be null", () -> profiles.contains(null));
    assertRejected("id must not be null", () -> profiles.similarity(null, "north"));
    assertRejected("otherId must not be null", () -> profiles.similarity("north", null));
    assertRejected("id must not be null", () -> profiles.mostSimilar(null, 1));
  }

  /** Rejects identifiers the table does not list, in either position of a comparison. */
  @Test
  void testUnlistedIdentifiers() {
    assertFalse(profiles.contains("atlantis"));
    assertRejected(UNLISTED, () -> profiles.similarity("atlantis", "north"));
    assertRejected(UNLISTED, () -> profiles.similarity("north", "atlantis"));
    assertRejected(UNLISTED, () -> profiles.mostSimilar("atlantis", 1));
  }

  /**
   * Rejects a result count that is not positive.
   *
   * @param count The invalid count.
   */
  @ParameterizedTest
  @ValueSource(ints = {0, -1, Integer.MIN_VALUE})
  void testNonPositiveCount(int count) {
    assertRejected("count must be positive", () -> profiles.mostSimilar("north", count));
  }

  /**
   * Queries use an identifier exactly as loaded: they are not stripped, case mapped or
   * normalized.
   *
   * @param query A spelling that differs from a listed identifier.
   */
  @ParameterizedTest
  @ValueSource(strings = {" north", "north ", "North", "NORTH", "\uFF4E\uFF4F\uFF52\uFF54\uFF48"})
  void testQueriesAreExact(String query) {
    assertTrue(profiles.contains("north"));
    assertFalse(profiles.contains(query));
  }

  /**
   * Rejects null and empty result identifiers.
   *
   * @param id The invalid result identifier.
   */
  @ParameterizedTest
  @NullAndEmptySource
  void testNeighborIdentifier(String id) {
    assertRejected("id must not be null or empty", () -> new PlaceProfiles.Neighbor(id, 0.0));
  }

  /**
   * Rejects non-finite scores.
   *
   * @param score The invalid score.
   */
  @ParameterizedTest
  @ValueSource(doubles = {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY})
  void testNonFiniteNeighborScore(double score) {
    assertRejected("similarity must be finite", () -> new PlaceProfiles.Neighbor("a", score));
  }

  /**
   * Rejects finite scores outside the cosine range.
   *
   * @param score The invalid score.
   */
  @ParameterizedTest
  @ValueSource(doubles = {-1.01, 1.01, -1.0000000000000002, 1.0000000000000002})
  void testOutOfRangeNeighborScore(double score) {
    assertRejected("similarity must be in [-1, 1]",
        () -> new PlaceProfiles.Neighbor("a", score));
  }

  /**
   * Accepts finite scores, including both endpoints of the cosine range.
   *
   * @param score The valid score.
   */
  @ParameterizedTest
  @ValueSource(doubles = {-1.0, -0.5, 0.0, 0.5, 1.0})
  void testValidNeighborScore(double score) {
    assertEquals(score, new PlaceProfiles.Neighbor("a", score).similarity());
  }
}
