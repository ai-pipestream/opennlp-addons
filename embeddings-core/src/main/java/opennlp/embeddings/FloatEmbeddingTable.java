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

/**
 * A float, row-major {@link EmbeddingTable}. Its working space is the original vector space, and
 * row norms are computed when the table is constructed. A table with a token mapping keeps its
 * rows as stored: model rows that map to the same stored row share its memory and its norm.
 */
final class FloatEmbeddingTable implements EmbeddingTable {

  // The stored rows, row-major; fewer than the model rows when a token mapping is present.
  private final float[] values;
  // The stored row of every model row; null when model row i is stored row i.
  private final int[] storedRows;
  private final int dimension;
  private final int rowCount;
  // The L2 norm of every stored row.
  private final double[] storedRowNorms;

  /**
   * Wraps a flat row-major matrix. The arrays are used as given; the loaders that construct this
   * table own them exclusively.
   *
   * @param values     The stored rows, a multiple of {@code dimension} floats.
   * @param storedRows The stored row of every model row, each between 0 and the stored row
   *                   count minus one, or {@code null} when model row {@code i} is stored row
   *                   {@code i}.
   * @param dimension  The row width.
   * @param rowCount   The number of model rows: {@code storedRows.length} when a mapping is
   *                   given, otherwise the stored row count.
   */
  FloatEmbeddingTable(float[] values, int[] storedRows, int dimension, int rowCount) {
    this.values = values;
    this.storedRows = storedRows;
    this.dimension = dimension;
    this.rowCount = rowCount;
    final int storedRowCount = values.length / dimension;
    this.storedRowNorms = new double[storedRowCount];
    for (int row = 0; row < storedRowCount; row++) {
      final int base = row * dimension;
      double sumOfSquares = 0;
      for (int d = 0; d < dimension; d++) {
        final float value = values[base + d];
        sumOfSquares += (double) value * value;
      }
      storedRowNorms[row] = Math.sqrt(sumOfSquares);
    }
  }

  /**
   * {@return the stored row that holds the vector of a model row}
   *
   * @param row The model row.
   */
  private int storedRow(int row) {
    return storedRows == null ? row : storedRows[row];
  }

  /** {@inheritDoc} */
  @Override
  public int rowCount() {
    return rowCount;
  }

  /** {@inheritDoc} */
  @Override
  public int dimension() {
    return dimension;
  }

  /** {@inheritDoc} */
  @Override
  public int pooledLength() {
    return dimension;
  }

  /** {@inheritDoc} */
  @Override
  public void addRow(int row, float weight, double[] sum) {
    final int base = storedRow(row) * dimension;
    if (weight == 1f) {
      for (int d = 0; d < dimension; d++) {
        sum[d] += values[base + d];
      }
    } else {
      for (int d = 0; d < dimension; d++) {
        sum[d] += (double) values[base + d] * weight;
      }
    }
  }

  /** {@inheritDoc} */
  @Override
  public double[] finishPooling(double[] sum) {
    return sum;
  }

  /** {@inheritDoc} */
  @Override
  public double[] prepareQuery(double[] query) {
    return query.clone();
  }

  /** {@inheritDoc} */
  @Override
  public double dot(int row, double[] preparedQuery) {
    final int base = storedRow(row) * dimension;
    double dot0 = 0;
    double dot1 = 0;
    double dot2 = 0;
    double dot3 = 0;
    int d = 0;
    for (final int limit = dimension - 3; d < limit; d += 4) {
      dot0 += preparedQuery[d] * values[base + d];
      dot1 += preparedQuery[d + 1] * values[base + d + 1];
      dot2 += preparedQuery[d + 2] * values[base + d + 2];
      dot3 += preparedQuery[d + 3] * values[base + d + 3];
    }
    double dot = dot0 + dot1 + dot2 + dot3;
    for (; d < dimension; d++) {
      dot += preparedQuery[d] * values[base + d];
    }
    return dot;
  }

  /** {@inheritDoc} */
  @Override
  public double rowNorm(int row) {
    return storedRowNorms[storedRow(row)];
  }
}
