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
package opennlp.embeddings.eval;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.embeddings.index.FlatFloatIndex;
import opennlp.embeddings.index.VectorIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The retrieval and fidelity metrics against values worked out by hand, with an index that
 * answers each query with a fixed ranking so every rank is known. The definitions match the
 * single-relevant-document case of {@code trec_eval} and BEIR: the reciprocal rank of the first
 * relevant hit within the depth, zero when it is not there, and recall as the share of queries
 * whose relevant document is within the depth.
 */
class SearchEvaluatorMetricsTest {

  private static final double DELTA = 1e-12;

  /**
   * Six queries over a four-document index, told apart by their first coordinate. Their
   * targets rank 1, 2, 3 and 4 in the full ranking; the fifth query embeds to zero and is not
   * counted; the sixth query's target is not in the index and scores zero.
   */
  private static final List<float[]> QUERIES = List.of(
      new float[] {1f, 1f}, new float[] {2f, 1f}, new float[] {3f, 1f},
      new float[] {4f, 1f}, new float[] {0f, 0f}, new float[] {6f, 1f});
  private static final List<String> TARGETS = List.of("a", "b", "c", "d", "a", "missing");
  private static final VectorIndex RANKED = new RankedIndex(Map.of(
      1f, List.of("a", "b", "c", "d"),
      2f, List.of("a", "b", "c", "d"),
      3f, List.of("a", "b", "c", "d"),
      4f, List.of("a", "b", "c", "d"),
      6f, List.of("a", "b", "c", "d")));

  /**
   * Five queries count. Their reciprocal ranks within depth k are 1, 1/2, 1/3, 1/4 and 0,
   * each cut to zero past k:
   * <ul>
   *   <li>k = 1: MRR = 1 / 5 = 0.2, recall@1 = 1/5, recall@k = 1/5;</li>
   *   <li>k = 2: MRR = (1 + 1/2) / 5 = 0.3, recall@k = 2/5;</li>
   *   <li>k = 3: MRR = (1 + 1/2 + 1/3) / 5 = 11/30, recall@k = 3/5;</li>
   *   <li>k = 10, beyond the four documents: MRR = (1 + 1/2 + 1/3 + 1/4) / 5 = 5/12,
   *   recall@k = 4/5.</li>
   * </ul>
   */
  @ParameterizedTest
  @CsvSource({
      "1, 0.2, 0.2",
      "2, 0.3, 0.4",
      "3, 0.36666666666666667, 0.6",
      "10, 0.41666666666666667, 0.8"})
  void testRetrievalMatchesHandComputedValues(int k, double mrr, double recallAtK) {
    final SearchEvaluator.RetrievalMetrics metrics =
        SearchEvaluator.retrieval("ranked", RANKED, QUERIES, TARGETS, k);

    assertEquals("ranked", metrics.name());
    assertEquals(5, metrics.queries());
    assertEquals(mrr, metrics.mrr(), DELTA);
    assertEquals(0.2, metrics.recallAt1(), DELTA);
    assertEquals(recallAtK, metrics.recallAtK(), DELTA);
  }

  /** Without a query that has a direction there is nothing to average, and every value is 0. */
  @Test
  void testRetrievalWithoutUsableQueriesIsZero() {
    final SearchEvaluator.RetrievalMetrics metrics = SearchEvaluator.retrieval(
        "ranked", RANKED, List.of(new float[] {0f, 0f}), List.of("a"), 3);

    assertEquals(new SearchEvaluator.RetrievalMetrics("ranked", 0, 0, 0, 0), metrics);
  }

  /**
   * Equal scores keep the index order: the id added first ranks first. With two identical
   * vectors the query for the id added second finds it at rank 2, so its reciprocal rank is
   * 1/2 and the mean over both queries is 3/4. A {@code trec_eval} run breaks such a tie by
   * descending document id instead.
   */
  @Test
  void testTiedScoresKeepIndexOrder() {
    final FlatFloatIndex index = new FlatFloatIndex(2);
    index.add("added-first", new float[] {1f, 0f});
    index.add("added-second", new float[] {1f, 0f});
    index.freeze();
    final List<float[]> queries = List.of(new float[] {1f, 0f}, new float[] {1f, 0f});

    final SearchEvaluator.RetrievalMetrics metrics = SearchEvaluator.retrieval("exact", index,
        queries, List.of("added-first", "added-second"), 2);

    assertEquals(0.75, metrics.mrr(), DELTA);
    assertEquals(0.5, metrics.recallAt1(), DELTA);
    assertEquals(1.0, metrics.recallAtK(), DELTA);
  }

  /**
   * Fidelity at k = 3. Query one: exact {a, b, c}, approximate {a, c, x}, an overlap of 2 and
   * the same first id. Query two: exact {d, e, f}, approximate {e, d, f}, an overlap of 3 and a
   * different first id. Recall = (2 + 3) / (3 + 3) = 5/6 and agreement = 1/2.
   */
  @Test
  void testFidelityMatchesHandComputedValues() {
    final VectorIndex exact = new RankedIndex(Map.of(
        1f, List.of("a", "b", "c", "z"), 2f, List.of("d", "e", "f", "z")));
    final VectorIndex approximate = new RankedIndex(Map.of(
        1f, List.of("a", "c", "x", "b"), 2f, List.of("e", "d", "f", "z")));

    final SearchEvaluator.Fidelity fidelity = SearchEvaluator.fidelity(exact, approximate,
        List.of(new float[] {1f, 1f}, new float[] {2f, 1f}), 3);

    assertEquals(5.0 / 6.0, fidelity.recallAtK(), DELTA);
    assertEquals(0.5, fidelity.rank1Agreement(), DELTA);
  }

  /**
   * When the exact index holds fewer ids than the depth, recall divides by the ids it returned:
   * two exact ids, one of them found, gives 1/2, not 1/10.
   */
  @Test
  void testFidelityDividesByTheExactResultsReturned() {
    final VectorIndex exact = new RankedIndex(Map.of(1f, List.of("a", "b")));
    final VectorIndex approximate = new RankedIndex(Map.of(1f, List.of("b", "x")));

    final SearchEvaluator.Fidelity fidelity = SearchEvaluator.fidelity(exact, approximate,
        List.<float[]>of(new float[] {1f, 1f}), 10);

    assertEquals(0.5, fidelity.recallAtK(), DELTA);
    assertEquals(0.0, fidelity.rank1Agreement(), DELTA);
  }

  /**
   * An index that answers a query with a fixed ranking chosen by the query's first coordinate,
   * cut to the requested depth. Scores fall by 0.1 per rank.
   */
  private static final class RankedIndex implements VectorIndex {

    private final Map<Float, List<String>> rankings;

    /**
     * Creates the index.
     *
     * @param rankings The full ranking for each first query coordinate.
     */
    private RankedIndex(Map<Float, List<String>> rankings) {
      this.rankings = rankings;
    }

    /** {@inheritDoc} */
    @Override
    public void add(String id, float[] vector) {
      throw new UnsupportedOperationException("The rankings are fixed");
    }

    /** {@inheritDoc} */
    @Override
    public void freeze() {
    }

    /** {@inheritDoc} */
    @Override
    public List<Hit> topK(float[] query, int k) {
      final List<String> ranking = rankings.getOrDefault(query[0], List.of());
      final List<Hit> hits = new ArrayList<>();
      for (int i = 0; i < Math.min(k, ranking.size()); i++) {
        hits.add(new Hit(ranking.get(i), 0.9 - 0.1 * i));
      }
      return hits;
    }

    /** {@inheritDoc} */
    @Override
    public int size() {
      return 4;
    }

    /** {@inheritDoc} */
    @Override
    public int dimension() {
      return 2;
    }
  }
}
