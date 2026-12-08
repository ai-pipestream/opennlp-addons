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
package opennlp.embeddings;

import java.util.Random;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the Gaussian Lloyd-Max grids and nearest-level encoding.
 */
class GaussianQuantizerTest {

  /**
   * Requires adjacent float levels to encode to their corresponding indices.
   *
   * @param lowerBits The float bits of the lower level.
   */
  @ParameterizedTest
  @ValueSource(ints = {0x3f800001, 0xbf800001, 0x00000001, 0x80000001})
  void testAdjacentLevelsEncodeToTheirIndices(int lowerBits) {
    final float lower = Float.intBitsToFloat(lowerBits);
    final float upper = Math.nextUp(lower);
    final GaussianQuantizer quantizer = GaussianQuantizer.fromLevels(
        new float[] {-2f, lower, upper, 2f});

    assertEquals(1, quantizer.encode(lower));
    assertEquals(2, quantizer.encode(upper));
  }

  /**
   * Tests float values near the exact midpoint between computed grid levels.
   *
   * @param bits The quantization width.
   */
  @ParameterizedTest
  @ValueSource(ints = {2, 3, 4})
  void testComputedGridMidpointUsesNearestLevel(int bits) {
    final GaussianQuantizer quantizer = GaussianQuantizer.forBits(bits);
    for (int upper = 1; upper < quantizer.levelCount(); upper++) {
      final double midpoint = ((double) quantizer.level(upper - 1) + quantizer.level(upper)) / 2;
      final float value = (float) midpoint;
      final int expected = value <= midpoint ? upper - 1 : upper;
      assertEquals(expected, quantizer.encode(value), "upper level " + upper);
    }
  }

  /** Selects the lower level at a representable midpoint. */
  @Test
  void testExactMidpointSelectsLowerLevel() {
    final GaussianQuantizer quantizer = GaussianQuantizer.fromLevels(
        new float[] {-3f, -1f, 1f, 3f});

    assertEquals(0, quantizer.encode(-2f));
    assertEquals(1, quantizer.encode(0f));
    assertEquals(2, quantizer.encode(2f));
  }

  @Test
  void testGridsMatchThePublishedLloydMaxTables() {
    // Reference values from Max, "Quantizing for minimum distortion", IRE Transactions on
    // Information Theory 6(1), 1960, table for the standard normal: the positive levels of the
    // symmetric optimal quantizer, printed to four decimals. Agreement is required to that
    // precision.
    assertPositiveLevels(GaussianQuantizer.forBits(2), 0.4528, 1.5104);
    assertPositiveLevels(GaussianQuantizer.forBits(3), 0.2451, 0.7560, 1.3439, 2.1520);
    assertPositiveLevels(GaussianQuantizer.forBits(4),
        0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326);
  }

  /**
   * Asserts the upper half of a symmetric grid, and by symmetry the lower half.
   *
   * @param quantizer The quantizer under test.
   * @param expected  The published positive levels, ascending.
   */
  private void assertPositiveLevels(GaussianQuantizer quantizer, double... expected) {
    final int half = quantizer.levelCount() / 2;
    assertEquals(expected.length, half);
    for (int i = 0; i < half; i++) {
      assertEquals(expected[i], quantizer.level(half + i), 1e-4,
          "positive level " + i + " must match the published Lloyd-Max table");
      assertEquals(-expected[i], quantizer.level(half - 1 - i), 1e-4,
          "negative level " + i + " must match the published Lloyd-Max table");
    }
  }

  /**
   * Requires each computed grid to be exactly symmetric about zero, as the optimal grid of a
   * symmetric density is, so that negating a value negates its reconstruction.
   *
   * @param bits The quantization width.
   */
  @ParameterizedTest
  @ValueSource(ints = {2, 3, 4})
  void testComputedGridIsExactlySymmetric(int bits) {
    final GaussianQuantizer quantizer = GaussianQuantizer.forBits(bits);
    final int last = quantizer.levelCount() - 1;
    for (int code = 0; code <= last; code++) {
      assertEquals(-quantizer.level(last - code), quantizer.level(code), 0f, "level " + code);
    }
  }

  /**
   * Requires each computed level to be the mean of the standard normal over the cell that
   * encodes to it, the condition that makes a Lloyd-Max grid optimal. The test integrates the
   * density independently: over {@code [a, b]} the first moment of {@code exp(-x^2/2)} is
   * {@code exp(-a^2/2) - exp(-b^2/2)}, and the mass is a fine composite Simpson sum.
   *
   * @param bits The quantization width.
   */
  @ParameterizedTest
  @ValueSource(ints = {2, 3, 4})
  void testComputedLevelsAreTheMeansOfTheirCells(int bits) {
    final GaussianQuantizer quantizer = GaussianQuantizer.forBits(bits);
    final int last = quantizer.levelCount() - 1;
    for (int code = 0; code <= last; code++) {
      // Beyond twelve standard deviations the density is below 1e-31 and cannot move a mean.
      final double lower = code == 0
          ? -12 : ((double) quantizer.level(code - 1) + quantizer.level(code)) / 2;
      final double upper = code == last
          ? 12 : ((double) quantizer.level(code) + quantizer.level(code + 1)) / 2;
      final double mean = (gaussian(lower) - gaussian(upper)) / gaussianMass(lower, upper);
      assertEquals(mean, quantizer.level(code), 1e-6,
          "level " + code + " must be the mean of its cell [" + lower + ", " + upper + "]");
    }
  }

  /**
   * {@return the unnormalized standard normal density {@code exp(-x^2/2)}}
   *
   * @param x The point.
   */
  private static double gaussian(double x) {
    return Math.exp(-x * x / 2);
  }

  /**
   * {@return the integral of {@link #gaussian(double)} over an interval, by composite Simpson
   * over 8192 panels}
   *
   * @param lower The lower bound.
   * @param upper The upper bound.
   */
  private static double gaussianMass(double lower, double upper) {
    final int panels = 8192;
    final double width = (upper - lower) / panels;
    double sum = gaussian(lower) + gaussian(upper);
    for (int i = 1; i < panels; i++) {
      sum += gaussian(lower + i * width) * (i % 2 == 1 ? 4 : 2);
    }
    return sum * width / 3;
  }

  @Test
  void testEncodePicksTheNearestLevel() {
    final Random random = new Random(42);
    for (int bits = GaussianQuantizer.MIN_BITS; bits <= GaussianQuantizer.MAX_BITS; bits++) {
      final GaussianQuantizer quantizer = GaussianQuantizer.forBits(bits);
      for (int trial = 0; trial < 10_000; trial++) {
        final float value = (float) (random.nextGaussian() * 2);
        final int code = quantizer.encode(value);
        final double encodedDistance = Math.abs(value - quantizer.level(code));
        for (int other = 0; other < quantizer.levelCount(); other++) {
          assertTrue(encodedDistance <= Math.abs(value - quantizer.level(other)) + 1e-6,
              "encode(" + value + ") chose level " + code + " but level " + other
                  + " is nearer");
        }
      }
    }
  }

  @Test
  void testEncodeCoversTheFullCodeRange() {
    final GaussianQuantizer quantizer = GaussianQuantizer.forBits(2);
    assertEquals(0, quantizer.encode(-10f));
    assertEquals(quantizer.levelCount() - 1, quantizer.encode(10f));
  }

  @Test
  void testFiniteGridMidpointsDoNotOverflow() {
    final float maximum = Float.MAX_VALUE;
    final GaussianQuantizer quantizer = GaussianQuantizer.fromLevels(new float[] {
        maximum / 4f, maximum / 2f, maximum * 0.75f, maximum
    });

    assertEquals(3, quantizer.encode(maximum));
  }

  @Test
  void testFromLevelsRoundTripsAGrid() {
    final GaussianQuantizer original = GaussianQuantizer.forBits(3);
    final GaussianQuantizer restored = GaussianQuantizer.fromLevels(original.levels());
    assertEquals(original.levelCount(), restored.levelCount());
    for (int code = 0; code < original.levelCount(); code++) {
      assertEquals(original.level(code), restored.level(code), 0f);
    }
    final Random random = new Random(7);
    for (int trial = 0; trial < 1_000; trial++) {
      final float value = (float) (random.nextGaussian() * 2);
      assertEquals(original.encode(value), restored.encode(value),
          "a restored grid must encode exactly like its source");
    }
  }

  /** {@return malformed grids, each with the message it must be refused with} */
  static Stream<Arguments> malformedGrids() {
    return Stream.of(
        Arguments.of(null, "levels must not be null"),
        Arguments.of(new float[] {1f, 2f, 3f},
            "levels must have a power-of-two length between 4 and 16, got 3"),
        Arguments.of(new float[] {1f, 2f},
            "levels must have a power-of-two length between 4 and 16, got 2"),
        Arguments.of(new float[32],
            "levels must have a power-of-two length between 4 and 16, got 32"),
        Arguments.of(new float[] {-1f, -1f, 1f, 2f}, "levels must be strictly ascending, but "
            + "level 1 (-1.0) is not above level 0 (-1.0)"),
        Arguments.of(new float[] {-1f, Float.NaN, 1f, 2f}, "Level 1 is not finite: NaN"),
        Arguments.of(new float[] {-1f, 0f, 1f, Float.POSITIVE_INFINITY},
            "Level 3 is not finite: Infinity"));
  }

  @ParameterizedTest
  @MethodSource("malformedGrids")
  void testFromLevelsRejectsMalformedGrids(float[] levels, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class,
        () -> GaussianQuantizer.fromLevels(levels)).getMessage());
  }

  @ParameterizedTest
  @ValueSource(ints = {Integer.MIN_VALUE, 0, 1, 5})
  void testUnsupportedBitWidthsAreRejected(int bits) {
    assertEquals("bits must be between 2 and 4, got " + bits,
        assertThrows(IllegalArgumentException.class,
            () -> GaussianQuantizer.forBits(bits)).getMessage());
  }
}
