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
package opennlp.embeddings.index;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.util.ParamChecks;

/**
 * Collects validated copies of ids and vectors during the single-threaded build phase. The
 * buffered vectors are joined into one row-major array, so the buffer holds at most
 * {@value #MAX_ARRAY_LENGTH} floats.
 */
final class VectorBuffer {

  /** The most elements one Java array is assumed to hold, as the JDK's own collections do. */
  static final int MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;

  private static final String DIMENSION = "dimension";

  private final int dimension;
  private final int capacity;
  private final List<String> ids = new ArrayList<>();
  private final Set<String> seen = new HashSet<>();
  private final List<float[]> rows = new ArrayList<>();

  /**
   * Creates an empty buffer that holds as many vectors as one row-major array can.
   *
   * @param dimension The dimension every vector must have. Must be between 1 and
   *                  {@value #MAX_ARRAY_LENGTH}.
   * @throws IllegalArgumentException Thrown if {@code dimension} is out of range.
   */
  VectorBuffer(int dimension) {
    this(dimension, Integer.MAX_VALUE);
  }

  /**
   * Creates an empty buffer with a vector limit.
   *
   * @param dimension The dimension every vector must have. Must be between 1 and
   *                  {@value #MAX_ARRAY_LENGTH}.
   * @param capacity  The most vectors to hold. Must be at least 1. The buffer holds fewer when
   *                  that many vectors would not fit in one row-major array.
   * @throws IllegalArgumentException Thrown if {@code dimension} or {@code capacity} is out of
   *     range.
   */
  VectorBuffer(int dimension, int capacity) {
    ParamChecks.requirePositive(dimension, DIMENSION);
    if (dimension > MAX_ARRAY_LENGTH) {
      throw new IllegalArgumentException(DIMENSION + " must be at most " + MAX_ARRAY_LENGTH
          + ", got " + dimension);
    }
    ParamChecks.requirePositive(capacity, "capacity");
    this.dimension = dimension;
    this.capacity = Math.min(capacity, MAX_ARRAY_LENGTH / dimension);
  }

  /**
   * Validates and stores one id and vector.
   *
   * @param id     The vector's id. Must not be {@code null} or blank, must not contain a carriage
   *               return, a line feed, or a surrogate that is not part of a pair, and must not
   *               already be present.
   * @param vector The vector. Must not be {@code null}, must have the buffer's dimension, and
   *               every value must be finite. The array is copied.
   * @throws IllegalArgumentException Thrown if {@code id} or {@code vector} is invalid.
   * @throws IllegalStateException Thrown if the buffer already holds {@link #capacity()}
   *     vectors.
   */
  void add(String id, float[] vector) {
    if (ids.size() == capacity) {
      throw new IllegalStateException("The index is full; it holds at most " + capacity
          + " vectors of dimension " + dimension);
    }
    IndexQueries.checkedId(id);
    ParamChecks.requireNonNullArg(vector, "vector");
    if (vector.length != dimension) {
      throw new IllegalArgumentException("vector has length " + vector.length
          + " but this index has dimension " + dimension);
    }
    for (int d = 0; d < dimension; d++) {
      if (!Float.isFinite(vector[d])) {
        throw new IllegalArgumentException("vector '" + id + "' has a non-finite value at "
            + "dimension " + d + ": " + vector[d]);
      }
    }
    if (!seen.add(id)) {
      throw new IllegalArgumentException("id '" + id + "' is already indexed");
    }
    ids.add(id);
    rows.add(vector.clone());
  }

  /** {@return the most vectors this buffer holds} */
  int capacity() {
    return capacity;
  }

  /** {@return the number of stored vectors} */
  int size() {
    return ids.size();
  }

  /** {@return the ids in add order, as an immutable list} */
  List<String> ids() {
    return List.copyOf(ids);
  }

  /** {@return the vectors flattened row-major, in add order} */
  float[] rowMajor() {
    final float[] rowMajor = new float[rows.size() * dimension];
    for (int row = 0; row < rows.size(); row++) {
      System.arraycopy(rows.get(row), 0, rowMajor, row * dimension, dimension);
    }
    return rowMajor;
  }
}
