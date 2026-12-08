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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests the checks of {@link GazetteerMatch}.
 */
class GazetteerMatchTest {

  /**
   * Verifies that the bounds of the similarity are accepted.
   *
   * @param similarity A similarity in {@code [0, 1]}.
   */
  @ParameterizedTest
  @ValueSource(doubles = {0.0, 0.5, 1.0})
  void testSimilarityInRange(double similarity) {
    final GazetteerEntry paris = GeoTestUtil.entry("Paris", "FR");
    assertEquals(similarity, new GazetteerMatch(paris, similarity).similarity());
  }

  /**
   * Verifies that a similarity outside {@code [0, 1]} is rejected with its value.
   *
   * @param similarity The similarity.
   */
  @ParameterizedTest
  @ValueSource(doubles = {-0.1, 1.1, Double.NaN, Double.POSITIVE_INFINITY})
  void testSimilarityOutOfRange(double similarity) {
    final GazetteerEntry paris = GeoTestUtil.entry("Paris", "FR");
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new GazetteerMatch(paris, similarity));
    assertEquals("similarity must be in [0, 1], got: " + similarity, e.getMessage());
  }

  /** Verifies that a match needs an entry. */
  @Test
  void testEntryRequired() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new GazetteerMatch(null, 1.0));
    assertEquals("entry must not be null", e.getMessage());
  }
}
