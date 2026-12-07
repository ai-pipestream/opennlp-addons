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

import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class BatchPlannerTest {

  private static void assertBatch(final BatchPlanner.Batch batch, final int width,
      final int... indices) {
    assertEquals(width, batch.width());
    assertArrayEquals(indices, batch.indices());
  }

  @Test
  void exactLengthGroupsEqualLengthsInCallOrder() {
    final List<BatchPlanner.Batch> batches =
        BatchPlanner.plan(new int[] {5, 3, 5, 7, 3}, PaddingStrategy.EXACT_LENGTH, 512);
    assertEquals(3, batches.size());
    assertBatch(batches.get(0), 5, 0, 2);
    assertBatch(batches.get(1), 3, 1, 4);
    assertBatch(batches.get(2), 7, 3);
  }

  @Test
  void longestOrdersByLengthAndPadsToTheLongest() {
    final List<BatchPlanner.Batch> batches =
        BatchPlanner.plan(new int[] {5, 3, 9, 3}, PaddingStrategy.LONGEST, 512);
    assertEquals(1, batches.size());
    assertBatch(batches.get(0), 9, 1, 3, 0, 2);
  }

  @Test
  void longestCutsWhereTheNextRowExceedsTheBound() {
    // 32 rows of 512 positions fill the bound, so the 33rd row starts a new batch.
    final int[] lengths = new int[33];
    Arrays.fill(lengths, 512);
    lengths[0] = 2;
    final List<BatchPlanner.Batch> batches =
        BatchPlanner.plan(lengths, PaddingStrategy.LONGEST, 512);
    assertEquals(2, batches.size());
    assertEquals(32, batches.get(0).indices().length);
    assertEquals(512, batches.get(0).width());
    assertBatch(batches.get(1), 512, 32);
  }

  @Test
  void maxLengthPadsEveryRowToTheMaximum() {
    final List<BatchPlanner.Batch> batches =
        BatchPlanner.plan(new int[] {4, 2, 3}, PaddingStrategy.MAX_LENGTH, 8192);
    assertEquals(2, batches.size());
    assertBatch(batches.get(0), 8192, 0, 1);
    assertBatch(batches.get(1), 8192, 2);
  }

  @Test
  void aRowWiderThanTheBoundRunsAlone() {
    final List<BatchPlanner.Batch> batches =
        BatchPlanner.plan(new int[] {20000, 20000}, PaddingStrategy.EXACT_LENGTH, 20000);
    assertEquals(2, batches.size());
    assertBatch(batches.get(0), 20000, 0);
    assertBatch(batches.get(1), 20000, 1);
  }

  @Test
  void noInputsPlanNoBatches() {
    assertEquals(List.of(), BatchPlanner.plan(new int[0], PaddingStrategy.LONGEST, 512));
  }

  @Test
  void autoMustBeResolvedFirst() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> BatchPlanner.plan(new int[] {2}, PaddingStrategy.AUTO, 512));
    assertEquals("padding must be resolved: AUTO", e.getMessage());
  }
}
