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

import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Tests the build-phase buffer's capacity and its row-major join. */
class VectorBufferTest {

  /**
   * Checks the capacity a buffer settles on: the requested limit, or fewer when that many
   * vectors would not fit in one array of {@code Integer.MAX_VALUE - 8} floats.
   *
   * @param dimension The vector dimension.
   * @param requested The requested vector limit.
   * @param expected The expected capacity.
   */
  @ParameterizedTest
  @CsvSource({
      "1, 2147483647, 2147483639",
      "1073741820, 2147483647, 1",
      "2147483639, 2147483647, 1",
      "4, 10, 10",
      "1073741819, 5, 2"})
  void testCapacityIsTheRequestedLimitOrOneArray(int dimension, int requested, int expected) {
    assertEquals(expected, new VectorBuffer(dimension, requested).capacity());
  }

  @Test
  void testTheDefaultCapacityIsOneArray() {
    assertEquals(5_592_405, new VectorBuffer(384).capacity());
  }

  @Test
  void testAFullBufferRejectsAnotherVectorAndKeepsItsRows() {
    final VectorBuffer buffer = new VectorBuffer(3, 2);
    buffer.add("Alice", new float[] {1f, 2f, 3f});
    buffer.add("Queen", new float[] {4f, 5f, 6f});

    final IllegalStateException e = assertThrows(IllegalStateException.class,
        () -> buffer.add("Rabbit", new float[] {7f, 8f, 9f}));
    assertEquals("The index is full; it holds at most 2 vectors of dimension 3", e.getMessage());
    assertEquals(2, buffer.size());
    assertEquals(List.of("Alice", "Queen"), buffer.ids());
    assertArrayEquals(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, buffer.rowMajor());
  }

  @ParameterizedTest
  @ValueSource(ints = {0, -1, Integer.MIN_VALUE})
  void testACapacityBelowOneIsRejected(int capacity) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new VectorBuffer(3, capacity));
    assertEquals("capacity must be positive", e.getMessage());
  }
}
