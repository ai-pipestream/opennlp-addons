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

import java.util.Arrays;

import opennlp.tools.util.ParamChecks;

/**
 * A scalar quantizer for standard-normal values: {@code 2^bits} representation levels minimizing
 * mean squared error over {@code N(0,1)}, with encoding by nearest level. A
 * {@link HadamardRotation} and per-row scaling let {@link QuantizedEmbeddingMatrix} use this one
 * fixed grid for every row.
 *
 * <p>The levels are the classic Lloyd-Max quantizer of the Gaussian (Max,
 * <a href="https://doi.org/10.1109/TIT.1960.1057548"><i>Quantizing for minimum
 * distortion</i></a>, IRE Transactions on Information Theory, 1960), computed here by Lloyd
 * iteration rather than copied from published tables, so the derivation is in this file and
 * reproducible. The iteration runs on the positive half of the density and the negative levels
 * mirror the positive ones, so every grid is exactly symmetric about zero and negating a value
 * negates its reconstruction. Computed grids are cached per bit width. Encoding compares against
 * the midpoints between adjacent levels.</p>
 *
 * <p>A quantized file stores its grid, and reading rebuilds the quantizer from the stored levels
 * through {@link #fromLevels(float[])}. Decoding therefore uses the serialized levels instead of
 * regenerating them.</p>
 *
 * <p>Instances are immutable and safe for concurrent use.</p>
 */
final class GaussianQuantizer {

  /** The smallest supported bit width. */
  static final int MIN_BITS = 2;

  /** The largest supported bit width. */
  static final int MAX_BITS = 4;

  // The outermost cell is integrated up to twelve standard deviations, where the density is
  // below 1e-31 and cannot move a level.
  private static final double LLOYD_TAIL = 12.0;
  // Simpson panels per cell. The float levels are the same at any count from 1024 up.
  private static final int LLOYD_PANELS = 1024;
  private static final double LLOYD_TOLERANCE = 1e-13;
  private static final int LLOYD_MAX_ITERATIONS = 10_000;

  private static final GaussianQuantizer[] CACHE = new GaussianQuantizer[MAX_BITS + 1];

  private final float[] levels;
  // Midpoints between adjacent levels: level i is nearest when the value lies in
  // (thresholds[i-1], thresholds[i]], with the outermost intervals unbounded.
  private final double[] thresholds;

  /**
   * Constructs a validated grid for {@link #forBits(int)} and
   * {@link #fromLevels(float[])}.
   *
   * @param levels The representation levels, ascending.
   */
  private GaussianQuantizer(float[] levels) {
    this.levels = levels;
    this.thresholds = new double[levels.length - 1];
    for (int i = 0; i < thresholds.length; i++) {
      thresholds[i] = ((double) levels[i] + levels[i + 1]) / 2.0;
    }
  }

  /**
   * {@return the quantizer for a bit width, computed once and cached}
   *
   * @param bits The bit width. Must be between {@link #MIN_BITS} and {@link #MAX_BITS}.
   * @throws IllegalArgumentException Thrown if {@code bits} is outside the supported range.
   */
  static GaussianQuantizer forBits(int bits) {
    requireSupportedBits(bits);
    synchronized (CACHE) {
      if (CACHE[bits] == null) {
        CACHE[bits] = new GaussianQuantizer(lloydMaxLevels(1 << bits));
      }
      return CACHE[bits];
    }
  }

  /**
   * {@return a quantizer over a stored grid, as read back from a quantized file}
   *
   * @param levels The representation levels, strictly ascending and finite, of a power-of-two
   *               length between {@code 2^MIN_BITS} and {@code 2^MAX_BITS}. The array is copied.
   * @throws IllegalArgumentException Thrown if {@code levels} is {@code null}, of an unsupported
   *     length, not strictly ascending, or not finite.
   */
  static GaussianQuantizer fromLevels(float[] levels) {
    ParamChecks.requireNonNullArg(levels, "levels");
    if (levels.length != Integer.highestOneBit(levels.length)
        || levels.length < 1 << MIN_BITS || levels.length > 1 << MAX_BITS) {
      throw new IllegalArgumentException("levels must have a power-of-two length between "
          + (1 << MIN_BITS) + " and " + (1 << MAX_BITS) + ", got " + levels.length);
    }
    for (int i = 0; i < levels.length; i++) {
      if (!Float.isFinite(levels[i])) {
        throw new IllegalArgumentException("Level " + i + " is not finite: " + levels[i]);
      }
      if (i > 0 && levels[i] <= levels[i - 1]) {
        throw new IllegalArgumentException("levels must be strictly ascending, but level "
            + i + " (" + levels[i] + ") is not above level " + (i - 1)
            + " (" + levels[i - 1] + ")");
      }
    }
    return new GaussianQuantizer(Arrays.copyOf(levels, levels.length));
  }

  /**
   * Requires a bit width within the supported range.
   *
   * @param bits The bit width to check.
   * @throws IllegalArgumentException Thrown if {@code bits} is outside the supported range.
   */
  static void requireSupportedBits(int bits) {
    if (bits < MIN_BITS || bits > MAX_BITS) {
      throw new IllegalArgumentException("bits must be between " + MIN_BITS + " and "
          + MAX_BITS + ", got " + bits);
    }
  }

  /** {@return the number of representation levels} */
  int levelCount() {
    return levels.length;
  }

  /**
   * {@return the representation level of a code}
   *
   * @param code The code, between 0 and {@code levelCount() - 1}.
   */
  float level(int code) {
    return levels[code];
  }

  /** {@return a copy of the representation levels, ascending} */
  float[] levels() {
    return Arrays.copyOf(levels, levels.length);
  }

  /**
   * {@return the code of the representation level nearest a value} Ties at a midpoint take the
   * lower level, a fixed convention so encoding is deterministic.
   *
   * @param value The value to encode.
   */
  int encode(float value) {
    int low = 0;
    int high = thresholds.length;
    while (low < high) {
      final int middle = (low + high) >>> 1;
      if (value <= thresholds[middle]) {
        high = middle;
      } else {
        low = middle + 1;
      }
    }
    return low;
  }

  /**
   * {@return the Lloyd-Max representation levels for the standard normal} Lloyd iteration on the
   * positive half: each cell is bounded by the midpoints to its neighbors, by zero below the
   * first positive level, and by {@link #LLOYD_TAIL} above the last; every level moves to the
   * mean of the density over its cell; repeat to a fixed point. The cell mean is
   * {@code (exp(-a^2/2) - exp(-b^2/2))} divided by the integral of {@code exp(-x^2/2)} over
   * {@code [a, b]}, the first moment in closed form and the mass by composite Simpson. Both vary
   * continuously with the cell bounds, so the iteration settles at the optimum. The negative
   * levels are the positive ones negated. The panel count, tolerance, and iteration cap are
   * constants of this file, so the result is deterministic.
   *
   * @param levelCount The number of levels, a power of two.
   */
  private static float[] lloydMaxLevels(int levelCount) {
    final int half = levelCount / 2;
    // Start with positive levels spread across the central mass.
    final double[] positive = new double[half];
    for (int i = 0; i < half; i++) {
      positive[i] = 6.0 * (i + 0.5) / levelCount;
    }
    final double[] moved = new double[half];
    for (int iteration = 0; iteration < LLOYD_MAX_ITERATIONS; iteration++) {
      double largestMove = 0;
      for (int i = 0; i < half; i++) {
        final double lower = i == 0 ? 0.0 : (positive[i - 1] + positive[i]) / 2;
        final double upper = i == half - 1 ? LLOYD_TAIL : (positive[i] + positive[i + 1]) / 2;
        moved[i] = (gaussian(lower) - gaussian(upper)) / gaussianMass(lower, upper);
        largestMove = Math.max(largestMove, Math.abs(moved[i] - positive[i]));
      }
      System.arraycopy(moved, 0, positive, 0, half);
      if (largestMove < LLOYD_TOLERANCE) {
        break;
      }
    }
    final float[] result = new float[levelCount];
    for (int i = 0; i < half; i++) {
      final float level = (float) positive[i];
      result[half + i] = level;
      result[half - 1 - i] = -level;
    }
    return result;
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
   * over {@link #LLOYD_PANELS} panels}
   *
   * @param lower The lower bound.
   * @param upper The upper bound.
   */
  private static double gaussianMass(double lower, double upper) {
    final double width = (upper - lower) / LLOYD_PANELS;
    double sum = gaussian(lower) + gaussian(upper);
    for (int i = 1; i < LLOYD_PANELS; i++) {
      sum += gaussian(lower + i * width) * (i % 2 == 1 ? 4 : 2);
    }
    return sum * width / 3;
  }
}
