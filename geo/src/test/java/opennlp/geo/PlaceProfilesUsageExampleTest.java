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

package opennlp.geo;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

/**
 * Runs the place profile examples of the manual on its project-authored table, and checks
 * the query contract on the same table.
 */
public class PlaceProfilesUsageExampleTest {

  /** The {@code example.tsv} of the manual: five fictional places. */
  private static final String TABLE = String.join("\n",
      "# fictional places: people per square km, median income, transit score",
      "id\tdensity\tincome\ttransit",
      "metroville\t12000\t72000\t8",
      "harborview\t11000\t68000\t9",
      "suburb-glen\t1800\t85000\t3",
      "farmdale\t120\t46000\t1",
      "mill-city\t9500\t52000\t7",
      "");

  /** Profiles loaded from {@link #TABLE}. */
  private static PlaceProfiles example;

  /**
   * Loads the table through the stream entry point.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @BeforeAll
  static void loadProfiles() throws IOException {
    example = PlaceProfilesTestSupport.load(TABLE);
  }

  /**
   * Runs the example of the manual: loads the file and queries a score and a ranking.
   *
   * @param directory The directory holding {@code example.tsv}.
   * @throws IOException Thrown if the file cannot be written or loaded.
   */
  @Test
  void testManualExample(@TempDir Path directory) throws IOException {
    final Path table = directory.resolve("profiles.tsv");
    Files.writeString(table, TABLE, StandardCharsets.UTF_8);

    final PlaceProfiles profiles = PlaceProfiles.load(table);
    final double score = profiles.similarity("metroville", "harborview");
    final List<PlaceProfiles.Neighbor> neighbors = profiles.mostSimilar("metroville", 4);

    Assertions.assertEquals(0.94217361531876, score, 1e-12);
    Assertions.assertEquals(List.of("harborview", "mill-city", "suburb-glen", "farmdale"),
        neighbors.stream().map(PlaceProfiles.Neighbor::id).toList());
    Assertions.assertEquals(score, neighbors.get(0).similarity());
    Assertions.assertEquals(0.27243341210254074, neighbors.get(1).similarity(), 1e-12);
    Assertions.assertEquals(-0.34971429214039584, neighbors.get(2).similarity(), 1e-12);
    Assertions.assertEquals(-0.9684681668897906, neighbors.get(3).similarity(), 1e-12);
  }

  /**
   * Runs the error example of the manual: a thousands separator in a value is reported with
   * its line, column and metric.
   *
   * @param directory The directory holding the malformed table.
   * @throws IOException Thrown if the file cannot be written.
   */
  @Test
  void testManualErrorExample(@TempDir Path directory) throws IOException {
    final Path table = directory.resolve("example.tsv");
    Files.writeString(table, TABLE.replace("52000", "52,000"), StandardCharsets.UTF_8);

    final InvalidFormatException error = Assertions.assertThrows(InvalidFormatException.class,
        () -> PlaceProfiles.load(table));
    Assertions.assertEquals("line 7: malformed value in column 3 (income): 52,000",
        error.getMessage());
  }

  /** Lists the metric names in column order and checks place membership. */
  @Test
  void testMetricsAndMembership() {
    Assertions.assertEquals(List.of("density", "income", "transit"), example.metrics());
    Assertions.assertTrue(example.contains("metroville"));
    Assertions.assertTrue(example.contains("mill-city"));
    Assertions.assertFalse(example.contains("shangri-la"));
  }

  /**
   * A place scores exactly one against itself, so a caller can test a score for identity.
   *
   * @param id The place compared with itself.
   */
  @ParameterizedTest
  @ValueSource(strings = {"metroville", "harborview", "suburb-glen", "farmdale", "mill-city"})
  void testSelfSimilarityIsExactlyOne(String id) {
    Assertions.assertEquals(1.0, example.similarity(id, id));
  }

  /**
   * The score of a pair does not depend on the order of the two places.
   *
   * @param id The first place.
   * @param otherId The second place.
   */
  @ParameterizedTest
  @CsvSource({"metroville, farmdale", "harborview, suburb-glen", "mill-city, metroville",
      "farmdale, suburb-glen"})
  void testSimilarityIsSymmetric(String id, String otherId) {
    Assertions.assertEquals(example.similarity(id, otherId), example.similarity(otherId, id));
  }

  /** Limits the ranking to the requested number of results. */
  @Test
  void testTruncatedRankingFromAnotherQueryPlace() {
    final List<PlaceProfiles.Neighbor> neighbors = example.mostSimilar("farmdale", 2);
    Assertions.assertEquals(2, neighbors.size());
    Assertions.assertEquals("suburb-glen", neighbors.get(0).id());
    Assertions.assertEquals("mill-city", neighbors.get(1).id());
    Assertions.assertEquals(0.15895265022433747, neighbors.get(0).similarity(), 1e-12);
    Assertions.assertEquals(-0.08091385909242901, neighbors.get(1).similarity(), 1e-12);
  }

  /** Returned metric names and rankings cannot modify the loaded example. */
  @Test
  void testImmutableResults() {
    Assertions.assertThrows(UnsupportedOperationException.class,
        () -> example.metrics().add("extra"));
    Assertions.assertThrows(UnsupportedOperationException.class,
        () -> example.mostSimilar("metroville", 2).clear());
    Assertions.assertEquals(3, example.metrics().size());
    Assertions.assertEquals(4, example.mostSimilar("metroville", Integer.MAX_VALUE).size());
  }

  /**
   * A single-place table has no comparative variation or neighbors.
   *
   * @throws IOException Thrown if the table cannot be loaded.
   */
  @Test
  void testSinglePlace() throws IOException {
    final PlaceProfiles single = PlaceProfilesTestSupport.load("id\tv\na\t42\n");
    Assertions.assertEquals(0.0, single.similarity("a", "a"));
    Assertions.assertTrue(single.mostSimilar("a", 1).isEmpty());
  }

  /**
   * Shared profiles return consistent rankings during concurrent queries.
   *
   * @throws InterruptedException Thrown if the test is interrupted.
   * @throws ExecutionException Thrown if a query task fails.
   */
  @Test
  void testConcurrentQueries() throws InterruptedException, ExecutionException {
    final List<PlaceProfiles.Neighbor> urban = example.mostSimilar("metroville", 4);
    final List<PlaceProfiles.Neighbor> rural = example.mostSimilar("farmdale", 4);
    final List<Callable<List<PlaceProfiles.Neighbor>>> tasks = new ArrayList<>();
    for (int i = 0; i < 64; i++) {
      final String id = i % 2 == 0 ? "metroville" : "farmdale";
      tasks.add(() -> example.mostSimilar(id, 4));
    }
    try (var executor = Executors.newFixedThreadPool(4)) {
      final var results = executor.invokeAll(tasks);
      for (int i = 0; i < results.size(); i++) {
        Assertions.assertEquals(i % 2 == 0 ? urban : rural, results.get(i).get());
      }
    }
  }

  /**
   * Table line order does not change scores or rankings.
   *
   * @param seed The shuffle seed.
   * @throws IOException Thrown if the reordered table cannot be loaded.
   */
  @ParameterizedTest
  @ValueSource(longs = {1, 7, 43, 91})
  void testRowOrder(long seed) throws IOException {
    final List<String> lines = TABLE.lines().toList();
    final List<String> data = new ArrayList<>(lines.subList(2, lines.size()));
    Collections.shuffle(data, new Random(seed));
    final PlaceProfiles reordered = PlaceProfilesTestSupport.load(
        lines.get(1) + "\n" + String.join("\n", data));
    Assertions.assertEquals(example.mostSimilar("metroville", 4),
        reordered.mostSimilar("metroville", 4));
    Assertions.assertEquals(example.mostSimilar("farmdale", 4),
        reordered.mostSimilar("farmdale", 4));
  }
}
