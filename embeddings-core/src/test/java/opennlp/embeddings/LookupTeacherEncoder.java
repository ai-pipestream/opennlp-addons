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

import java.util.ArrayList;
import java.util.List;

import opennlp.embeddings.spi.TeacherEncoder;

/**
 * A teacher whose hidden state at a position is the table row of the token id there: it
 * mean-pools the rows of each sequence in double precision, as a transformer teacher pools its
 * last hidden states, and like a real teacher it rejects a batch of unequal lengths. It records
 * every batch it encodes and how often it was closed, so a test can check what the distillation
 * fed it. A test that needs a misbehaving teacher overrides {@link #encodeBatch(long[][])}.
 */
class LookupTeacherEncoder implements TeacherEncoder {

  private final float[][] table;
  private final List<long[][]> batches = new ArrayList<>();
  private int closeCount;

  /**
   * Creates a teacher over a table.
   *
   * @param table The hidden state of each teacher token id; row {@code i} is id {@code i}.
   */
  LookupTeacherEncoder(float[][] table) {
    this.table = table;
  }

  /** {@inheritDoc} */
  @Override
  public float[][] encodeBatch(long[][] batch) {
    for (final long[] sequence : batch) {
      if (sequence.length != batch[0].length) {
        throw new IllegalArgumentException("batch is ragged: sequence lengths differ");
      }
    }
    batches.add(batch);
    final float[][] pooled = new float[batch.length][];
    for (int b = 0; b < batch.length; b++) {
      final double[] sum = new double[table[0].length];
      for (final long id : batch[b]) {
        final float[] row = table[(int) id];
        for (int d = 0; d < sum.length; d++) {
          sum[d] += row[d];
        }
      }
      pooled[b] = new float[sum.length];
      for (int d = 0; d < sum.length; d++) {
        pooled[b][d] = (float) (sum[d] / batch[b].length);
      }
    }
    return pooled;
  }

  /** {@inheritDoc} */
  @Override
  public void close() {
    closeCount++;
  }

  /** {@return the batches encoded so far, in call order} */
  List<long[][]> batches() {
    return batches;
  }

  /** {@return the number of sequences of each batch encoded so far, in call order} */
  List<Integer> batchSizes() {
    final List<Integer> sizes = new ArrayList<>(batches.size());
    for (final long[][] batch : batches) {
      sizes.add(batch.length);
    }
    return sizes;
  }

  /** {@return how many times {@link #close()} was called} */
  int closeCount() {
    return closeCount;
  }
}
