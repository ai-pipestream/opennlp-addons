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
import java.util.List;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.IntFunction;
import java.util.stream.Stream;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The {@link VectorIndex} lifecycle and validation contract, run against both implementations:
 * build-phase validation, the freeze boundary, and the query result guarantees.
 */
class VectorIndexContractTest {

  private static final int DIMENSION = 8;

  static Stream<Arguments> indexes() {
    return Stream.of(
        Arguments.of(Named.<IntFunction<VectorIndex>>of("flat", FlatFloatIndex::new)),
        Arguments.of(Named.<IntFunction<VectorIndex>>of("turboquant",
            dimension -> new TurboQuantIndex(dimension, 4, 42))));
  }

  /** {@return a unit vector along the given axis} */
  private float[] axis(int d) {
    final float[] vector = new float[DIMENSION];
    vector[d] = 1f;
    return vector;
  }

  /** Returns a copy of a vector multiplied by a positive factor. */
  private float[] scaled(float[] vector, float factor) {
    final float[] scaled = vector.clone();
    for (int i = 0; i < scaled.length; i++) {
      scaled[i] *= factor;
    }
    return scaled;
  }

  /** {@return each case once per index, with the index factory as the first argument} */
  private static Stream<Arguments> withEachIndex(Arguments... cases) {
    return indexes().flatMap(index -> Stream.of(cases).map(single -> {
      final Object[] values = single.get();
      final Object[] combined = new Object[values.length + 1];
      combined[0] = index.get()[0];
      System.arraycopy(values, 0, combined, 1, values.length);
      return Arguments.of(combined);
    }));
  }

  @Test
  void testHitScoresMayReachBothEndsOfTheCosineRange() {
    assertEquals(-1.0, new VectorIndex.Hit("inverse", -1.0).score());
    assertEquals(1.0, new VectorIndex.Hit("same", 1.0).score());
  }

  static Stream<Arguments> invalidHits() {
    return Stream.of(
        Arguments.of(null, 0.0, "id must not be null or blank"),
        Arguments.of(" ", 0.0, "id must not be null or blank"),
        Arguments.of("two\nlines", 0.0, "id must not contain a carriage return or line feed"),
        Arguments.of("two\rlines", 0.0, "id must not contain a carriage return or line feed"),
        Arguments.of("row", Double.NaN, "score must be finite and between -1 and 1, got NaN"),
        Arguments.of("row", Double.NEGATIVE_INFINITY,
            "score must be finite and between -1 and 1, got -Infinity"),
        Arguments.of("row", Double.POSITIVE_INFINITY,
            "score must be finite and between -1 and 1, got Infinity"),
        Arguments.of("row", -1.01, "score must be finite and between -1 and 1, got -1.01"),
        Arguments.of("row", 1.01, "score must be finite and between -1 and 1, got 1.01"));
  }

  @ParameterizedTest
  @MethodSource("invalidHits")
  void testAnInvalidHitIsRejected(String id, double score, String message) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new VectorIndex.Hit(id, score));
    assertEquals(message, e.getMessage());
  }

  /**
   * An id made of Unicode whitespace only (no-break space, ideographic space, line separator) is
   * blank for a hit and for every index, exactly like an ASCII space.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testUnicodeBlankHitIdsAreRejected(String blank) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new VectorIndex.Hit(blank, 0.0));
    assertEquals("id must not be null or blank", e.getMessage());
  }

  static Stream<Arguments> unicodeBlankIds() {
    return withEachIndex(Arguments.of("\u00A0"), Arguments.of("\u3000"),
        Arguments.of("\u2028"));
  }

  /** Every index treats a Unicode whitespace id as blank, as {@link VectorIndex.Hit} does. */
  @ParameterizedTest
  @MethodSource("unicodeBlankIds")
  void testUnicodeBlankIdsAreRejected(IntFunction<VectorIndex> factory, String blank) {
    final VectorIndex index = factory.apply(DIMENSION);
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> index.add(blank, axis(0)));
    assertEquals("id must not be null or blank", e.getMessage());
  }

  static Stream<Arguments> idsWithAnUnpairedSurrogate() {
    return Stream.of(
        Arguments.of("Alice\uD83D", "id must not contain an unpaired surrogate, found U+D83D "
            + "at index 5"),
        Arguments.of("\uDC07Rabbit", "id must not contain an unpaired surrogate, found U+DC07 "
            + "at index 0"),
        Arguments.of("\uD83D\uDC07 and \uDC07", "id must not contain an unpaired surrogate, "
            + "found U+DC07 at index 7"));
  }

  /** The ids file is UTF-8, which cannot encode a surrogate that is not part of a pair. */
  @ParameterizedTest
  @MethodSource("idsWithAnUnpairedSurrogate")
  void testAHitIdWithAnUnpairedSurrogateIsRejected(String id, String message) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new VectorIndex.Hit(id, 0.0));
    assertEquals(message, e.getMessage());
  }

  static Stream<Arguments> indexesAndIdsWithAnUnpairedSurrogate() {
    return withEachIndex(idsWithAnUnpairedSurrogate().toArray(Arguments[]::new));
  }

  /**
   * An index refuses an id it could not write to its UTF-8 ids file, and stays as it was.
   */
  @ParameterizedTest
  @MethodSource("indexesAndIdsWithAnUnpairedSurrogate")
  void testAnIdWithAnUnpairedSurrogateIsRejected(IntFunction<VectorIndex> factory, String id,
                                                 String message) {
    final VectorIndex index = factory.apply(DIMENSION);

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> index.add(id, axis(0)));
    assertEquals(message, e.getMessage());
    assertEquals(0, index.size());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testSelfRetrievalRanksTheIndexedVectorFirst(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    for (int d = 0; d < 4; d++) {
      index.add("axis-" + d, axis(d));
    }
    index.freeze();

    for (int d = 0; d < 4; d++) {
      final List<VectorIndex.Hit> hits = index.topK(axis(d), 2);
      assertEquals(2, hits.size());
      assertEquals("axis-" + d, hits.get(0).id());
      assertTrue(hits.get(0).score() > 0.9, "self similarity: " + hits.get(0).score());
      assertTrue(hits.get(0).score() >= hits.get(1).score(), "ordering");
    }
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testKBeyondTheSizeReturnsEverything(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("a", axis(0));
    index.add("b", axis(1));
    index.freeze();

    assertEquals(2, index.topK(axis(0), 100).size());
    assertEquals(List.of("a", "b"),
        index.topK(axis(0), Integer.MAX_VALUE).stream().map(VectorIndex.Hit::id).toList());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testAnEmptyIndexAnswersNoHits(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.freeze();
    assertEquals(0, index.size());
    assertTrue(index.topK(axis(0), 3).isEmpty());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testAZeroQueryHasNoDirectionAndAnswersNoHits(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("a", axis(0));
    index.freeze();
    assertTrue(index.topK(new float[DIMENSION], 3).isEmpty());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testANonzeroSmallQueryRetainsItsDirection(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    final float[] small = axis(0);
    small[0] = 1e-15f;
    index.add("small", small);
    index.freeze();

    final List<VectorIndex.Hit> hits = index.topK(small, 1);
    assertEquals(1, hits.size());
    assertEquals("small", hits.get(0).id());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testAZeroVectorScoresZeroInsteadOfNaN(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("zero", new float[DIMENSION]);
    index.freeze();

    final List<VectorIndex.Hit> hits = index.topK(axis(0), 1);
    assertEquals(1, hits.size());
    assertEquals(0.0, hits.get(0).score());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testTheFreezeBoundaryIsEnforcedBothWays(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("a", axis(0));
    final IllegalStateException early =
        assertThrows(IllegalStateException.class, () -> index.topK(axis(0), 1));
    assertEquals("The index is not frozen; freeze() ends the build phase", early.getMessage());
    index.freeze();
    index.freeze();
    final IllegalStateException late =
        assertThrows(IllegalStateException.class, () -> index.add("b", axis(1)));
    assertEquals("The index is frozen; vectors can no longer be added", late.getMessage());
    assertEquals(1, index.size());
    assertEquals(DIMENSION, index.dimension());
  }

  /** {@return a vector along the second axis with one value replaced} */
  private static float[] withValue(int dimension, float value) {
    final float[] vector = new float[DIMENSION];
    vector[1] = 1f;
    vector[dimension] = value;
    return vector;
  }

  /** {@return every index paired with each invalid id or vector and its message} */
  static Stream<Arguments> invalidAdds() {
    return withEachIndex(
        Arguments.of(null, withValue(1, 1f), "id must not be null or blank"),
        Arguments.of("  ", withValue(1, 1f), "id must not be null or blank"),
        Arguments.of("b\nc", withValue(1, 1f),
            "id must not contain a carriage return or line feed"),
        Arguments.of("b\rc", withValue(1, 1f),
            "id must not contain a carriage return or line feed"),
        Arguments.of("a", withValue(1, 1f), "id 'a' is already indexed"),
        Arguments.of("b", null, "vector must not be null"),
        Arguments.of("b", new float[3], "vector has length 3 but this index has dimension 8"),
        Arguments.of("b", withValue(2, Float.POSITIVE_INFINITY),
            "vector 'b' has a non-finite value at dimension 2: Infinity"),
        Arguments.of("b", withValue(2, Float.NaN),
            "vector 'b' has a non-finite value at dimension 2: NaN"));
  }

  @ParameterizedTest
  @MethodSource("invalidAdds")
  void testAnInvalidAddIsRejectedAndChangesNothing(IntFunction<VectorIndex> factory, String id,
                                                   float[] vector, String message) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("a", axis(0));

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> index.add(id, vector));
    assertEquals(message, e.getMessage());
    assertEquals(1, index.size());
    index.freeze();
    assertEquals(List.of("a"), index.topK(axis(0), 5).stream().map(VectorIndex.Hit::id).toList());
  }

  /** {@return every index paired with each invalid query and its message} */
  static Stream<Arguments> invalidQueries() {
    return withEachIndex(
        Arguments.of(null, 1, "query must not be null"),
        Arguments.of(new float[3], 1, "query has length 3 but this index has dimension 8"),
        Arguments.of(withValue(1, 1f), 0, "k must be positive"),
        Arguments.of(withValue(1, 1f), -1, "k must be positive"),
        Arguments.of(withValue(2, Float.NaN), 1,
            "query has a non-finite value at dimension 2: NaN"),
        Arguments.of(withValue(2, Float.POSITIVE_INFINITY), 1,
            "query has a non-finite value at dimension 2: Infinity"),
        Arguments.of(withValue(2, Float.NEGATIVE_INFINITY), 1,
            "query has a non-finite value at dimension 2: -Infinity"));
  }

  @ParameterizedTest
  @MethodSource("invalidQueries")
  void testAnInvalidQueryIsRejected(IntFunction<VectorIndex> factory, float[] query, int k,
                                    String message) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("a", axis(0));
    index.freeze();

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> index.topK(query, k));
    assertEquals(message, e.getMessage());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testEqualScoresRetainInsertionOrder(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("first", axis(0));
    index.add("second", axis(0));
    index.add("third", axis(0));
    index.freeze();

    assertEquals(List.of("first", "second"), index.topK(axis(0), 2).stream()
        .map(VectorIndex.Hit::id)
        .toList());
  }

  /**
   * Multiplying a vector by a power of two changes no bit of its cosine, so twenty such
   * multiples tie and the first five added are returned, in the order they were added.
   */
  @ParameterizedTest
  @MethodSource("indexes")
  void testManyTiesBeyondKRetainInsertionOrder(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    final float[] direction = {1f, -2f, 3f, 0f, 0.5f, 0f, -1f, 4f};
    index.add("other", axis(5));
    for (int i = 0; i < 20; i++) {
      index.add("multiple-" + i, scaled(direction, (float) Math.scalb(1.0, i - 10)));
    }
    index.freeze();

    final List<VectorIndex.Hit> hits = index.topK(direction, 5);
    assertEquals(List.of("multiple-0", "multiple-1", "multiple-2", "multiple-3", "multiple-4"),
        hits.stream().map(VectorIndex.Hit::id).toList());
    assertEquals(1, hits.stream().mapToDouble(VectorIndex.Hit::score).distinct().count());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testAddedVectorsAreCopied(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    final float[] first = axis(0);
    index.add("first", first);
    index.add("second", axis(1));
    first[0] = 0f;
    first[1] = 1f;
    index.freeze();

    assertEquals("first", index.topK(axis(0), 1).get(0).id());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testQueriesAreNotModified(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("Alice", axis(0));
    index.freeze();
    final float[] query = scaled(axis(0), 7f);
    final float[] original = query.clone();

    index.topK(query, 1);

    assertArrayEquals(original, query);
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testPositiveScalingDoesNotChangeCosineResults(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    final float[] direction = axis(0);
    direction[1] = 2f;
    index.add("Alice", direction);
    index.add("Queen", axis(1));
    index.freeze();

    final List<VectorIndex.Hit> small = index.topK(scaled(direction, 1e-30f), 2);
    final List<VectorIndex.Hit> large = index.topK(scaled(direction, 1e30f), 2);

    assertEquals(small.stream().map(VectorIndex.Hit::id).toList(),
        large.stream().map(VectorIndex.Hit::id).toList());
    for (int i = 0; i < small.size(); i++) {
      assertEquals(small.get(i).score(), large.get(i).score(), 1e-6);
    }
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testConcurrentQueriesReturnTheSameResults(IntFunction<VectorIndex> factory)
      throws InterruptedException, ExecutionException {
    final Random random = new Random(29);
    final VectorIndex index = factory.apply(DIMENSION);
    for (int row = 0; row < 300; row++) {
      index.add("passage-" + row, gaussian(random));
    }
    index.freeze();
    final List<float[]> queries = new ArrayList<>();
    final List<List<VectorIndex.Hit>> expected = new ArrayList<>();
    for (int q = 0; q < 32; q++) {
      queries.add(gaussian(random));
      expected.add(index.topK(queries.get(q), 10));
    }

    final ExecutorService threads = Executors.newFixedThreadPool(8);
    try {
      final List<Callable<List<List<VectorIndex.Hit>>>> rounds = new ArrayList<>();
      for (int round = 0; round < 16; round++) {
        rounds.add(() -> queries.stream().map(query -> index.topK(query, 10)).toList());
      }
      for (final Future<List<List<VectorIndex.Hit>>> answered : threads.invokeAll(rounds)) {
        assertEquals(expected, answered.get());
      }
    } finally {
      threads.shutdownNow();
    }
  }

  /** {@return a vector of standard normal values} */
  private float[] gaussian(Random random) {
    final float[] vector = new float[DIMENSION];
    for (int d = 0; d < DIMENSION; d++) {
      vector[d] = (float) random.nextGaussian();
    }
    return vector;
  }

  /**
   * The smallest positive float squares to zero in float arithmetic, but the indexes accumulate
   * norms in double precision, so a vector of such values keeps its direction.
   */
  @ParameterizedTest
  @MethodSource("indexes")
  void testSubnormalVectorsKeepTheirDirection(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    index.add("first-axis", scaled(axis(0), Float.MIN_VALUE));
    index.add("second-axis", scaled(axis(1), Float.MIN_VALUE));
    index.freeze();

    final List<VectorIndex.Hit> first = index.topK(scaled(axis(0), Float.MIN_VALUE), 2);
    final List<VectorIndex.Hit> second = index.topK(axis(1), 2);
    assertEquals(List.of("first-axis", "second-axis"),
        first.stream().map(VectorIndex.Hit::id).toList());
    assertEquals(List.of("second-axis", "first-axis"),
        second.stream().map(VectorIndex.Hit::id).toList());
    assertTrue(first.get(0).score() > 0.9, "self similarity: " + first.get(0).score());
  }

  @ParameterizedTest
  @MethodSource("indexes")
  void testLargestFiniteQueryValuesProduceABoundedScore(IntFunction<VectorIndex> factory) {
    final VectorIndex index = factory.apply(DIMENSION);
    final float[] vector = new float[DIMENSION];
    java.util.Arrays.fill(vector, Float.MAX_VALUE);
    index.add("maximum", vector);
    index.freeze();

    final double score = index.topK(vector, 1).get(0).score();
    assertTrue(Double.isFinite(score), "score: " + score);
    assertTrue(score >= -1.0 && score <= 1.0, "score: " + score);
    assertTrue(score > 0.9, "self similarity: " + score);
  }

  static Stream<Arguments> dimensionsBeyondOneArray() {
    return withEachIndex(Arguments.of(Integer.MAX_VALUE - 7), Arguments.of(Integer.MAX_VALUE));
  }

  /** A dimension no float array can hold leaves room for no vector, so it is refused at once. */
  @ParameterizedTest
  @MethodSource("dimensionsBeyondOneArray")
  void testADimensionBeyondOneArrayIsRejected(IntFunction<VectorIndex> factory, int dimension) {
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> factory.apply(dimension));
    assertEquals("dimension must be at most 2147483639, got " + dimension, e.getMessage());
  }

  static Stream<Arguments> dimensionsBelowOne() {
    return withEachIndex(Arguments.of(0), Arguments.of(-1), Arguments.of(Integer.MIN_VALUE));
  }

  @ParameterizedTest
  @MethodSource("dimensionsBelowOne")
  void testADimensionBelowOneIsRejected(IntFunction<VectorIndex> factory, int dimension) {
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> factory.apply(dimension));
    assertEquals("dimension must be positive", e.getMessage());
  }
}
