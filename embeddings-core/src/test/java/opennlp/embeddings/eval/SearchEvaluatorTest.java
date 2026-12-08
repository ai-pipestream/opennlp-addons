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

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.embeddings.StaticEmbeddingModel;
import opennlp.embeddings.corpus.CasePassage;
import opennlp.embeddings.corpus.DictionaryEntry;
import opennlp.embeddings.index.FlatFloatIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The evaluator on a tiny deterministic fixture: metric ranges and structure, the self-labeling
 * ground truth, determinism across runs, and both report renderings.
 */
class SearchEvaluatorTest {

  private static final List<CasePassage> PASSAGES = List.of(
      new CasePassage("p-king", "King v. Queen", "1 U.S. 1", "1900-01-01", "1",
          "king queen king queen"),
      new CasePassage("p-man", "Man v. Woman", "1 U.S. 2", "1900-01-02", "1",
          "man woman man woman"),
      new CasePassage("p-apple", "In re Apple", "1 U.S. 3", "1900-01-03", "1",
          "apple apple apple apple"));

  private static final List<DictionaryEntry> DICTIONARY = List.of(
      new DictionaryEntry("KING", "royal man on the throne, a king"),
      new DictionaryEntry("APPLE", "an apple, a fruit"));

  @TempDir
  static Path modelDir;
  private static StaticEmbeddingModel model;

  @BeforeAll
  static void loadModel() throws IOException {
    opennlp.embeddings.EmbeddingTestFixtures.writeAnalogyDirectory(modelDir);
    model = StaticEmbeddingModel.load(modelDir);
  }

  private static SearchEvaluator.Report run() {
    return SearchEvaluator.run(model, PASSAGES, DICTIONARY, 4, 42, 2);
  }

  @Test
  void testMetricsAreCompleteAndInRange() {
    final SearchEvaluator.Report report = run();

    assertEquals(3, report.passageCount());
    assertEquals(3, report.indexedPassageCount());
    assertEquals(2, report.headwordCount());
    assertEquals(2, report.indexedHeadwordCount());
    assertEquals(model.dimension(), report.dimension());
    assertEquals(4, report.bits());
    assertEquals(2, report.topK());
    assertEquals(3, report.flat().rows());
    assertEquals(3, report.quantized().rows());
    assertTrue(report.flat().storageBytesPerVector() > 0);
    assertTrue(report.quantized().storageBytesPerVector() > 0);
    assertTrue(report.flat().queriesPerSecond() > 0);
    assertTrue(report.quantized().queriesPerSecond() > 0);
    for (final double ratio : new double[] {report.fidelityRecallAtK(),
        report.fidelityAgreement()}) {
      assertTrue(ratio >= 0 && ratio <= 1, "ratio " + ratio);
    }
    assertEquals(2, report.definitionToHeadword().size());
    assertEquals(2, report.halfPassage().size());
  }

  @Test
  void testInputDerivedTargetsAreRecovered() {
    final SearchEvaluator.Report report = run();

    // Three well-separated passages at k = 2: the quantized top-2 matches the exact top-2.
    assertEquals(1.0, report.fidelityRecallAtK(), 1e-12);
    assertEquals(1.0, report.fidelityAgreement(), 1e-12);
    // The definitions name their headwords' words, so both indexes solve the retrieval.
    for (final SearchEvaluator.RetrievalMetrics m : report.definitionToHeadword()) {
      assertEquals(2, m.queries());
      assertEquals(1.0, m.recallAt1(), 1e-12, m.name());
      assertEquals(1.0, m.mrr(), 1e-12, m.name());
    }
    // A half passage repeats the same words, so it embeds onto its own passage exactly.
    for (final SearchEvaluator.RetrievalMetrics m : report.halfPassage()) {
      assertEquals(3, m.queries());
      assertEquals(1.0, m.recallAt1(), 1e-12, m.name());
    }
  }

  @Test
  void testMetricsAreDeterministic() {
    final SearchEvaluator.Report first = run();
    final SearchEvaluator.Report second = run();

    assertEquals(first.fidelityRecallAtK(), second.fidelityRecallAtK());
    assertEquals(first.fidelityAgreement(), second.fidelityAgreement());
    assertEquals(first.definitionToHeadword(), second.definitionToHeadword());
    assertEquals(first.halfPassage(), second.halfPassage());
  }

  @Test
  void testMarkdownAndTsvRenderTheSameNumbers() {
    final SearchEvaluator.Report report = run();
    final String markdown = report.toMarkdown();
    final String tsv = report.toTsv();

    assertTrue(markdown.contains("| exact |"), markdown);
    assertTrue(markdown.contains("| turboquant |"), markdown);
    assertTrue(markdown.contains("recall@2 vs exact | 1.000"), markdown);
    assertTrue(tsv.contains("fidelity.recallAtK\t1.000"), tsv);
    assertTrue(tsv.contains("passages\t3"), tsv);
    assertTrue(tsv.contains("passages.indexed\t3"), tsv);
    assertTrue(tsv.contains("headwords.indexed\t2"), tsv);
    assertTrue(tsv.contains("fidelity.queries\t3"), tsv);
    assertTrue(markdown.contains("3 passages (3 indexable)"), markdown);
    assertTrue(tsv.contains("definitionToHeadword.exact.mrr\t1.000"), tsv);
    assertTrue(tsv.contains("definitionToHeadword.exact.zeroVectorQueries\t0"), tsv);
    assertTrue(markdown.contains("| index | queries | zero-vector queries | MRR@2 |"), markdown);
  }

  @Test
  void testAnEmptyDictionarySkipsThatEvaluation() {
    final SearchEvaluator.Report report =
        SearchEvaluator.run(model, PASSAGES, List.of(), 4, 42, 2);
    assertEquals(0, report.headwordCount());
    assertTrue(report.definitionToHeadword().isEmpty());
    // The markdown still renders, with an empty section table.
    assertTrue(report.toMarkdown().contains("Definition to headword"));
  }

  @Test
  void testInvalidArgumentsAreRejected() {
    assertMessage("model must not be null",
        () -> SearchEvaluator.run(null, PASSAGES, DICTIONARY, 4, 42, 2));
    assertMessage("passages must not be null or empty",
        () -> SearchEvaluator.run(model, null, DICTIONARY, 4, 42, 2));
    assertMessage("passages must not be null or empty",
        () -> SearchEvaluator.run(model, List.of(), DICTIONARY, 4, 42, 2));
    assertMessage("dictionary must not be null",
        () -> SearchEvaluator.run(model, PASSAGES, null, 4, 42, 2));
    assertMessage("topK must be at least 1: 0",
        () -> SearchEvaluator.run(model, PASSAGES, DICTIONARY, 4, 42, 0));
    assertMessage("bits must be between 2 and 4: 9",
        () -> SearchEvaluator.run(model, PASSAGES, DICTIONARY, 9, 42, 2));
    assertMessage("bits must be between 2 and 4: 1",
        () -> SearchEvaluator.run(model, PASSAGES, DICTIONARY, 1, 42, 2));
  }

  /**
   * Asserts that an action throws {@link IllegalArgumentException} with a message.
   *
   * @param message The expected message.
   * @param action  The action.
   */
  private static void assertMessage(String message, Executable action) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, action).getMessage());
  }

  @Test
  void testFidelityUsesTheNumberOfExactResultsAtDepthBeyondTheCorpus() {
    final SearchEvaluator.Report report =
        SearchEvaluator.run(model, PASSAGES, List.of(), 4, 42, 10);

    assertEquals(1.0, report.fidelityRecallAtK(), 1e-12);
    assertEquals(1.0, report.fidelityAgreement(), 1e-12);
  }

  /**
   * A passage that embeds to the zero vector is not indexed and is left out of fidelity, which
   * measures quantization loss on indexed vectors. Its half-passage query still counts, as a
   * zero-vector miss, so a model that cannot embed a passage scores lower for it.
   */
  @Test
  void testZeroPassageEmbeddingsAreNotIndexedOrCountedForFidelity() {
    final List<CasePassage> passages = List.of(
        PASSAGES.get(0),
        new CasePassage("p-zero", "Unknown", "", "", "", "zzzzzzzz"));

    final SearchEvaluator.Report report =
        SearchEvaluator.run(model, passages, List.of(), 4, 42, 1);

    assertEquals(1, report.flat().rows());
    assertEquals(1, report.quantized().rows());
    assertEquals(1, report.indexedPassageCount());
    assertEquals(1.0, report.fidelityRecallAtK(), 1e-12);
    assertEquals(1.0, report.fidelityAgreement(), 1e-12);
    for (final SearchEvaluator.RetrievalMetrics metrics : report.halfPassage()) {
      assertEquals(2, metrics.queries(), metrics.name());
      assertEquals(1, metrics.zeroVectorQueries(), metrics.name());
      assertEquals(0.5, metrics.recallAt1(), 1e-12, metrics.name());
      assertEquals(0.5, metrics.mrr(), 1e-12, metrics.name());
    }
  }

  /**
   * A headword that embeds to the zero vector cannot be found, so its definition query counts
   * as a miss instead of disappearing from the means.
   */
  @Test
  void testZeroHeadwordEmbeddingsAreNotRetrievalCandidates() {
    final List<DictionaryEntry> dictionary =
        List.of(new DictionaryEntry("ZZZZZZZZ", "king queen"));

    final SearchEvaluator.Report report =
        SearchEvaluator.run(model, List.of(PASSAGES.get(0)), dictionary, 4, 42, 1);

    assertEquals(2, report.definitionToHeadword().size());
    assertEquals(0, report.indexedHeadwordCount());
    for (final SearchEvaluator.RetrievalMetrics metrics : report.definitionToHeadword()) {
      assertEquals(1, metrics.queries(), metrics.name());
      assertEquals(0, metrics.zeroVectorQueries(), metrics.name());
      assertEquals(0.0, metrics.mrr(), 1e-12, metrics.name());
      assertEquals(0.0, metrics.recallAt1(), 1e-12, metrics.name());
    }
  }

  @Test
  void testNullCollectionElementsAreRejectedAtTheApiBoundary() {
    final List<CasePassage> passages = new ArrayList<>(PASSAGES);
    passages.add(null);
    final List<DictionaryEntry> dictionary = new ArrayList<>(DICTIONARY);
    dictionary.add(null);

    assertMessage("passages must not contain null at index 3",
        () -> SearchEvaluator.run(model, passages, DICTIONARY, 4, 42, 1));
    assertMessage("dictionary must not contain null at index 2",
        () -> SearchEvaluator.run(model, PASSAGES, dictionary, 4, 42, 1));
  }

  @Test
  void testDuplicateIdentifiersAreRejectedAtTheApiBoundary() {
    final List<CasePassage> passages = List.of(PASSAGES.get(0), PASSAGES.get(0));
    final List<DictionaryEntry> dictionary = List.of(DICTIONARY.get(0), DICTIONARY.get(0));

    assertMessage("passage id must be unique: p-king",
        () -> SearchEvaluator.run(model, passages, DICTIONARY, 4, 42, 1));
    assertMessage("dictionary headword must be unique: KING",
        () -> SearchEvaluator.run(model, PASSAGES, dictionary, 4, 42, 1));
  }

  /**
   * A passage id becomes an index id, which cannot hold a line break. The evaluator names the
   * passage before it embeds anything, instead of failing in the index build.
   */
  @ParameterizedTest
  @ValueSource(strings = {"p\nline", "p\rreturn"})
  void testPassageIdsWithLineBreaksAreRejectedBeforeEmbedding(String id) {
    final List<CasePassage> passages = List.of(PASSAGES.get(0),
        new CasePassage(id, "Line v. Break", "", "", "1", "king queen"));

    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> SearchEvaluator.run(model, passages, DICTIONARY, 4, 42, 1));
    assertEquals("passage id must not contain a carriage return or line feed at index 1",
        e.getMessage());
  }

  @Test
  void testAnAllZeroPassageCorpusIsRejected() {
    final List<CasePassage> passages = List.of(
        new CasePassage("p-zero", "Unknown", "", "", "", "zzzzzzzz"));

    assertMessage("passages must contain at least one text with a usable embedding",
        () -> SearchEvaluator.run(model, passages, List.of(), 4, 42, 1));
  }

  @Test
  void testReportCopiesRetrievalMetricLists() {
    final List<SearchEvaluator.RetrievalMetrics> mutable = new ArrayList<>();
    mutable.add(new SearchEvaluator.RetrievalMetrics("exact", 1, 0, 1.0, 1.0, 1.0));
    final SearchEvaluator.IndexMetrics flat =
        new SearchEvaluator.IndexMetrics("exact", 1, 8.0, 0, 1.0);
    final SearchEvaluator.IndexMetrics quantized =
        new SearchEvaluator.IndexMetrics("turboquant", 1, 9.0, 0, 1.0);
    final SearchEvaluator.Report report = new SearchEvaluator.Report(
        1, 1, 1, 1, 2, 8, 0, 4, 1, 0,
        flat, quantized, 1.0, 1.0, mutable, List.of());

    mutable.clear();

    assertEquals(1, report.definitionToHeadword().size());
  }

  @Test
  void testPublicMetricRecordsRejectInvalidValues() {
    assertMessage("name must not be null or blank",
        () -> new SearchEvaluator.IndexMetrics(" ", 1, 8.0, 0, 1.0));
    assertMessage("storageBytesPerVector must be finite and nonnegative: NaN",
        () -> new SearchEvaluator.IndexMetrics("exact", 1, Double.NaN, 0, 1.0));
    assertMessage("queriesPerSecond must be finite and nonnegative: Infinity",
        () -> new SearchEvaluator.IndexMetrics("exact", 1, 8.0, 0, Double.POSITIVE_INFINITY));
    assertMessage("mrr must be between 0 and 1: 1.1",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 1, 0, 1.1, 1.0, 1.0));
    assertMessage("name must not contain a tab, carriage return, line feed, or pipe",
        () -> new SearchEvaluator.RetrievalMetrics("bad\tname", 1, 0, 1.0, 1.0, 1.0));
    assertMessage("name must not contain a tab, carriage return, line feed, or pipe",
        () -> new SearchEvaluator.RetrievalMetrics("bad|name", 1, 0, 1.0, 1.0, 1.0));
    assertMessage("metrics must be zero when queries is zero",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 0, 0, 1.0, 1.0, 1.0));
    assertMessage("metrics must satisfy recallAt1 <= mrr <= recallAtK",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 1, 0, 0.4, 0.5, 0.8));
    assertMessage("metrics must satisfy recallAt1 <= mrr <= recallAtK",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 1, 0, 0.9, 0.5, 0.8));
    assertMessage("zeroVectorQueries must not exceed queries: 2 > 1",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 1, 2, 0, 0, 0));
    assertMessage("recallAtK must not exceed the share of queries with a direction",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 2, 1, 1.0, 1.0, 1.0));
  }

  /**
   * A negative count or duration is reported with the {@code ParamChecks} message, not as a
   * floating-point value.
   */
  @Test
  void testNegativeCountsAndDurationsAreRejected() {
    assertMessage("rows must not be negative",
        () -> new SearchEvaluator.IndexMetrics("exact", -1, 8.0, 0, 1.0));
    assertMessage("buildMillis must not be negative",
        () -> new SearchEvaluator.IndexMetrics("exact", 1, 8.0, -5, 1.0));
    assertMessage("queries must not be negative",
        () -> new SearchEvaluator.RetrievalMetrics("exact", -2, 0, 0, 0, 0));
    assertMessage("zeroVectorQueries must not be negative",
        () -> new SearchEvaluator.RetrievalMetrics("exact", 1, -1, 0, 0, 0));
    assertMessage("embedMillis must not be negative",
        () -> new SearchEvaluator.Report(1, 1, 0, 0, 2, 8, 0, 4, 1, -3,
            new SearchEvaluator.IndexMetrics("exact", 1, 8.0, 0, 1.0),
            new SearchEvaluator.IndexMetrics("turboquant", 1, 9.0, 0, 1.0),
            1.0, 1.0, List.of(), List.of()));
  }

  @Test
  void testRetrievalCountsUsableQueriesWhenAnIndexReturnsNoHits() {
    final FlatFloatIndex emptyIndex = new FlatFloatIndex(2);
    emptyIndex.freeze();

    final SearchEvaluator.RetrievalMetrics metrics = SearchEvaluator.retrieval(
        "empty", emptyIndex, List.of(new float[] {1f, 0f}), List.of("target"), 1);

    assertEquals(1, metrics.queries());
    assertEquals(0.0, metrics.recallAtK());
  }

  @Test
  void testFirstHalfCutsAtUnicodeWhitespace() {
    assertEquals("one two", SearchEvaluator.firstHalf("one two three four"));
    assertEquals("one\u2003two", SearchEvaluator.firstHalf("one\u2003two\u2003three\u2003four"));
  }

  /** The half cut and the metric names follow Unicode White_Space, not only ASCII space. */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testFirstHalfAndMetricNamesUseUnicodeWhitespace(String space) {
    assertEquals("one" + space + "two",
        SearchEvaluator.firstHalf("one" + space + "two" + space + "three" + space + "four"));
    assertThrows(IllegalArgumentException.class,
        () -> new SearchEvaluator.IndexMetrics(space, 1, 8.0, 0, 1.0));
    assertThrows(IllegalArgumentException.class,
        () -> new SearchEvaluator.RetrievalMetrics(space, 1, 0, 1.0, 1.0, 1.0));
  }

  @Test
  void testFirstHalfDoesNotSplitASupplementaryCodePoint() {
    final String emoji = Character.toString(0x1f600);
    assertEquals(emoji, SearchEvaluator.firstHalf(emoji.repeat(3)));
  }

  @Test
  void testReportRejectsInconsistentCountsAndNullMetricLists() {
    final SearchEvaluator.IndexMetrics flat =
        new SearchEvaluator.IndexMetrics("exact", 1, 8.0, 0, 1.0);
    final SearchEvaluator.IndexMetrics quantized =
        new SearchEvaluator.IndexMetrics("turboquant", 1, 9.0, 0, 1.0);
    final List<SearchEvaluator.RetrievalMetrics> metricsWithNull = new ArrayList<>();
    metricsWithNull.add(null);

    assertMessage("indexedPassageCount must not exceed passageCount: 2 > 1",
        () -> new SearchEvaluator.Report(1, 2, 0, 0, 2, 8, 0, 4, 1, 0,
            flat, quantized, 1.0, 1.0, List.of(), List.of()));
    assertMessage("index row counts must equal indexedPassageCount: 2",
        () -> new SearchEvaluator.Report(2, 2, 0, 0, 2, 8, 0, 4, 1, 0,
            flat, quantized, 1.0, 1.0, List.of(), List.of()));
    assertMessage("definitionToHeadword must not be null",
        () -> new SearchEvaluator.Report(1, 1, 0, 0, 2, 8, 0, 4, 1, 0,
            flat, quantized, 1.0, 1.0, null, List.of()));
    assertMessage("definitionToHeadword must not contain null at index 0",
        () -> new SearchEvaluator.Report(1, 1, 0, 0, 2, 8, 0, 4, 1, 0,
            flat, quantized, 1.0, 1.0, metricsWithNull, List.of()));
    assertMessage("fidelityRecallAtK must be between 0 and 1: NaN",
        () -> new SearchEvaluator.Report(1, 1, 0, 0, 2, 8, 0, 4, 1, 0,
            flat, quantized, Double.NaN, 1.0, List.of(), List.of()));
  }
}
