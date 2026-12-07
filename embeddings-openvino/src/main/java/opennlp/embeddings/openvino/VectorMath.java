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
package opennlp.embeddings.openvino;

import java.lang.foreign.MemorySegment;

/**
 * Pools token vectors into sentence vectors and scales vectors to unit length. The methods read
 * the tensor data in place, so they work on the memory of an OpenVINO output tensor as well as on
 * a heap segment.
 */
final class VectorMath {

  /** The smallest norm a vector is divided by, so a zero vector stays zero. */
  static final double NORM_FLOOR = 1e-12;

  private VectorMath() {
  }

  /**
   * Pools the token vectors of one input of a {@code [batch, tokens, hidden]} output. Mean
   * pooling sums in {@code double} and divides by the number of positions whose mask is set, at
   * least one.
   *
   * @param pooling How the token vectors are combined.
   * @param data The output tensor data.
   * @param format The element type of {@code data}.
   * @param rowStart The index of the first element of the input's first token vector.
   * @param dimension The length of a token vector.
   * @param mask The attention mask of the input, one value per token position of the row.
   * @return A new array holding the sentence vector.
   */
  static float[] pool(final Pooling pooling, final MemorySegment data, final FloatFormat format,
      final long rowStart, final int dimension, final long[] mask) {
    if (pooling == Pooling.CLS) {
      return copy(data, format, rowStart, dimension);
    }
    final double[] sum = new double[dimension];
    int count = 0;
    for (int t = 0; t < mask.length; t++) {
      if (mask[t] != 0) {
        final long start = rowStart + (long) t * dimension;
        for (int d = 0; d < dimension; d++) {
          sum[d] += format.get(data, start + d);
        }
        count++;
      }
    }
    final int divisor = Math.max(count, 1);
    final float[] vector = new float[dimension];
    for (int d = 0; d < dimension; d++) {
      vector[d] = (float) (sum[d] / divisor);
    }
    return vector;
  }

  /**
   * Copies one vector out of tensor data.
   *
   * @param data The tensor data.
   * @param format The element type of {@code data}.
   * @param start The index of the first element of the vector.
   * @param dimension The length of the vector.
   * @return A new array holding the vector.
   */
  static float[] copy(final MemorySegment data, final FloatFormat format, final long start,
      final int dimension) {
    final float[] vector = new float[dimension];
    for (int d = 0; d < dimension; d++) {
      vector[d] = format.get(data, start + d);
    }
    return vector;
  }

  /**
   * Scales a vector to unit length in place. The norm is summed in {@code double} and divided
   * by no less than {@value #NORM_FLOOR}, so a zero vector stays zero.
   *
   * @param vector The vector to scale.
   */
  static void normalize(final float[] vector) {
    double squares = 0;
    for (final float value : vector) {
      squares += (double) value * value;
    }
    final double norm = Math.max(Math.sqrt(squares), NORM_FLOOR);
    for (int d = 0; d < vector.length; d++) {
      vector[d] = (float) (vector[d] / norm);
    }
  }
}
