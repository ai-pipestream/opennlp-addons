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
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.WhitespaceMode;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests the argument checks of {@link RegionVote}, one row of a region ballot.
 */
public class RegionVoteTest {

  private static final String BLANK_CODE = "countryCode must not be null or blank";
  private static final String SHARE_RANGE = "share must be in (0, 1]";

  @ParameterizedTest
  @MethodSource("invalidVotes")
  void testInvalidRowsAreRejected(String countryCode, double share, String message) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new RegionVote(countryCode, share));
    assertEquals(message, e.getMessage());
  }

  private static Stream<Arguments> invalidVotes() {
    return Stream.of(
        Arguments.of(null, 0.5, BLANK_CODE),
        Arguments.of("", 0.5, BLANK_CODE),
        Arguments.of(" ", 0.5, BLANK_CODE),
        Arguments.of(" ", 0.5, BLANK_CODE),
        Arguments.of("　", 0.5, BLANK_CODE),
        Arguments.of("AU", 0.0, SHARE_RANGE),
        Arguments.of("AU", -0.1, SHARE_RANGE),
        Arguments.of("AU", 1.1, SHARE_RANGE),
        Arguments.of("AU", Double.NaN, SHARE_RANGE));
  }

  /**
   * The blank check follows the Unicode White_Space property whatever the active
   * {@link WhitespaceMode}: U+0085 (next line) is not whitespace under the legacy
   * definition, but a country code made of it is still blank.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testBlankCheckIgnoresTheWhitespaceMode() {
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
          () -> new RegionVote("\u0085", 0.5));
      assertEquals(BLANK_CODE, e.getMessage());
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  @Test
  void testShareBoundsAreAccepted() {
    assertEquals(1.0, new RegionVote("AU", 1.0).share(), 0.0);
    assertEquals(Double.MIN_VALUE, new RegionVote("AU", Double.MIN_VALUE).share(), 0.0);
  }
}
