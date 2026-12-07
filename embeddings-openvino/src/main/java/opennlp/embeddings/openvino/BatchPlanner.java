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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

/**
 * Splits the inputs of one call into the batches that run as single inferences. No batch exceeds
 * {@value #MAX_BATCH_TOKEN_POSITIONS} token positions, its row count times its row width, but
 * every batch has at least one row, so an input wider than the bound runs alone.
 */
final class BatchPlanner {

  /** The upper bound on the token positions of one inference: 32 rows of 512 tokens. */
  static final int MAX_BATCH_TOKEN_POSITIONS = 16384;

  /**
   * One inference.
   *
   * @param indices The indices of the inputs of the batch, in the order of its rows.
   * @param width The row width of the batch: every row is padded to it.
   */
  record Batch(int[] indices, int width) {
  }

  private BatchPlanner() {
  }

  /**
   * Plans the batches of one call.
   *
   * @param lengths The tokenized length of every input of the call, in call order. Every length
   *     is at least {@code 1} and at most {@code maxLength}.
   * @param padding The padding strategy. Must not be {@link PaddingStrategy#AUTO}.
   * @param maxLength The maximum tokenized length, the row width under
   *     {@link PaddingStrategy#MAX_LENGTH}.
   * @return The batches. Every input index occurs in exactly one batch.
   * @throws IllegalArgumentException Thrown if {@code padding} is {@link PaddingStrategy#AUTO}.
   */
  static List<Batch> plan(final int[] lengths, final PaddingStrategy padding,
      final int maxLength) {
    final List<Batch> batches = new ArrayList<>();
    switch (padding) {
      case EXACT_LENGTH -> {
        final Map<Integer, List<Integer>> byLength = new LinkedHashMap<>();
        for (int i = 0; i < lengths.length; i++) {
          byLength.computeIfAbsent(lengths[i], length -> new ArrayList<>()).add(i);
        }
        for (final Map.Entry<Integer, List<Integer>> group : byLength.entrySet()) {
          addCapped(batches, group.getValue().stream().mapToInt(Integer::intValue).toArray(),
              group.getKey());
        }
      }
      case MAX_LENGTH -> addCapped(batches, IntStream.range(0, lengths.length).toArray(),
          maxLength);
      case LONGEST -> {
        final int[] order = IntStream.range(0, lengths.length).boxed()
            .sorted(Comparator.comparingInt(i -> lengths[i]))
            .mapToInt(Integer::intValue).toArray();
        int from = 0;
        for (int i = 0; i < order.length; i++) {
          // Sorted ascending, so the row being added is the widest of its batch.
          final long width = lengths[order[i]];
          if (i > from && (i - from + 1) * width > MAX_BATCH_TOKEN_POSITIONS) {
            batches.add(new Batch(Arrays.copyOfRange(order, from, i), lengths[order[i - 1]]));
            from = i;
          }
        }
        if (from < order.length) {
          batches.add(new Batch(Arrays.copyOfRange(order, from, order.length),
              lengths[order[order.length - 1]]));
        }
      }
      default -> throw new IllegalArgumentException("padding must be resolved: " + padding);
    }
    return batches;
  }

  /**
   * Adds inputs that all run at one row width as consecutive batches of at most
   * {@value #MAX_BATCH_TOKEN_POSITIONS} token positions and at least one row.
   *
   * @param batches The batches to add to.
   * @param indices The input indices, in the order they run.
   * @param width The row width they run at.
   */
  private static void addCapped(final List<Batch> batches, final int[] indices, final int width) {
    final int rows = Math.max(1, MAX_BATCH_TOKEN_POSITIONS / width);
    for (int from = 0; from < indices.length; from += rows) {
      batches.add(new Batch(Arrays.copyOfRange(indices, from, Math.min(from + rows,
          indices.length)), width));
    }
  }
}
