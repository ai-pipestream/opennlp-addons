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
package opennlp.addons.eval.vector;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.addons.eval.EvalReport;
import opennlp.addons.eval.EvalRuns;
import opennlp.embeddings.StaticEmbeddingModel;
import opennlp.embeddings.corpus.CasePassage;
import opennlp.embeddings.corpus.DictionaryEntry;
import opennlp.embeddings.eval.SearchEvaluator;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs {@link SearchEvaluator} over a static embedding model and a normalized passage corpus,
 * the production evaluation behind the {@code EvalVectorSearch} command of embeddings-cli.
 *
 * <p>Data: {@code <eval root>/vector-search/model/} holds a {@link StaticEmbeddingModel}
 * directory, {@code passages.jsonl} the normalized passages and {@code dictionary.tsv} the
 * dictionary entries, both as the embeddings corpus tools write them. The quantized index uses
 * 4 bits and the evaluation depth is 10, the command's defaults.</p>
 *
 * <p>The thresholds are regression floors: the fidelity of the 4-bit index against the exact
 * scan must stay high, and the half-passage retrieval, where the first half of a passage
 * queries its own passage, must keep finding the source. Definition-to-headword retrieval is
 * recorded with a low floor because it depends on the dictionary's coverage of the corpus.
 * The TSV report is the measurement.</p>
 */
class VectorSearchEvalTest {

  static final String DATASET = "vector-search";
  static final String MODEL_DIRECTORY = "model";
  static final String PASSAGES_FILE = "passages.jsonl";
  static final String DICTIONARY_FILE = "dictionary.tsv";

  /** How to get the data, for the skip messages. */
  static final String SOURCE = "dev/legal-corpus/README.md shows how the fetch scripts and "
      + "the embeddings commands NormalizeDictionary, NormalizeReporter and DistillModel write "
      + DICTIONARY_FILE + ", " + PASSAGES_FILE + " and the " + MODEL_DIRECTORY + " directory";

  /** The name {@link SearchEvaluator} gives the exact index in its metrics. */
  static final String EXACT_INDEX = "exact";
  static final int BITS = 4;
  static final long SEED = 42L;
  static final int TOP_K = 10;

  static final double MIN_FIDELITY_RECALL = 0.80;
  static final double MIN_FIDELITY_AGREEMENT = 0.50;
  static final double MIN_HALF_PASSAGE_RECALL = 0.50;
  static final double MIN_HALF_PASSAGE_QUANTIZED_RECALL = 0.40;
  static final double MIN_DEFINITION_MRR = 0.02;

  /** The words of the fixture model; the list index is the matrix row. */
  static final List<String> FIXTURE_VOCABULARY =
      List.of("[CLS]", "[SEP]", "[UNK]", "king", "queen", "man", "woman", "apple");

  /** The rows of the fixture model: the special pieces are zero, the words differ in direction. */
  static final float[][] FIXTURE_ROWS =
      {{0f, 0f}, {0f, 0f}, {0f, 0f}, {3f, 3f}, {2f, 4f}, {2f, 1f}, {1f, 2f}, {-3f, -1f}};

  @Test
  void testExactAndQuantizedSearch() throws IOException {
    final Path dataset = EvalRuns.assumeDirectory(EvalRuns.DATA.dataset(DATASET), SOURCE);
    EvalRuns.assumeDirectory(dataset.resolve(MODEL_DIRECTORY), SOURCE);
    EvalRuns.assumeFile(dataset.resolve(PASSAGES_FILE), SOURCE);
    EvalRuns.assumeFile(dataset.resolve(DICTIONARY_FILE), SOURCE);
    EvalRuns.finish(DATASET, evaluate(dataset));
  }

  @Test
  void testFixtureCorpusWithATinyModel(@TempDir Path root) throws IOException {
    final Path dataset = EvalRuns.fixtures(root).dataset(DATASET);
    writeFixtureModel(Files.createDirectory(dataset.resolve(MODEL_DIRECTORY)));
    final List<EvalReport> reports = evaluate(dataset);
    final String model = "static 2d vocabulary 8 terms 0";
    assertEquals(List.of("fidelity.recallAt10", "fidelity.rank1Agreement",
        "halfPassage.recallAt10", "halfPassage.mrr", "halfPassage.recallAt10", "halfPassage.mrr",
        "definitionToHeadword.mrr", "definitionToHeadword.mrr", "exact.qps", "turboquant.qps",
        "passages.indexed"), reports.stream().map(EvalReport::metric).toList());
    // With three passages and depth 10 both indexes return every passage, so the quantized
    // top 10 always equals the exact one. Each half passage repeats its passage's words and
    // each definition names its headword, so the exact index ranks every target first.
    assertEquals(EvalReport.atLeast("fidelity.recallAt10", DATASET, model + " turboquant4", 1.0,
        MIN_FIDELITY_RECALL), reports.get(0));
    assertEquals(EvalReport.atLeast("halfPassage.recallAt10", DATASET, model + " exact", 1.0,
        MIN_HALF_PASSAGE_RECALL), reports.get(2));
    assertEquals(EvalReport.atLeast("halfPassage.mrr", DATASET, model + " exact", 1.0,
        EvalRuns.RECORDED), reports.get(3));
    assertEquals(EvalReport.atLeast("definitionToHeadword.mrr", DATASET, model + " exact", 1.0,
        MIN_DEFINITION_MRR), reports.get(6));
    assertEquals(EvalReport.atLeast("passages.indexed", DATASET, model, 3, 1.0),
        reports.get(10));
  }

  /**
   * Runs the evaluation on one data directory.
   *
   * @param dataset The directory with the model directory, the passages and the dictionary.
   * @return The reports: index fidelity, half-passage recall and MRR and definition MRR for
   *         each index, the query throughput of each index and the indexed passage count.
   * @throws IOException Thrown if a file cannot be read.
   */
  static List<EvalReport> evaluate(Path dataset) throws IOException {
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(dataset.resolve(MODEL_DIRECTORY));
    final List<CasePassage> passages = CasePassage.readJsonl(dataset.resolve(PASSAGES_FILE));
    final List<DictionaryEntry> dictionary =
        DictionaryEntry.readTsv(dataset.resolve(DICTIONARY_FILE));
    final SearchEvaluator.Report report =
        SearchEvaluator.run(model, passages, dictionary, BITS, SEED, TOP_K);

    final String modelName = "static " + report.dimension() + "d vocabulary "
        + report.vocabularySize() + " terms " + report.termCount();
    final List<EvalReport> reports = new ArrayList<>();
    reports.add(EvalReport.atLeast("fidelity.recallAt" + TOP_K, DATASET,
        modelName + " turboquant" + BITS, report.fidelityRecallAtK(), MIN_FIDELITY_RECALL));
    reports.add(EvalReport.atLeast("fidelity.rank1Agreement", DATASET,
        modelName + " turboquant" + BITS, report.fidelityAgreement(), MIN_FIDELITY_AGREEMENT));
    for (final SearchEvaluator.RetrievalMetrics metrics : report.halfPassage()) {
      final boolean exact = EXACT_INDEX.equals(metrics.name());
      reports.add(EvalReport.atLeast("halfPassage.recallAt" + TOP_K, DATASET,
          modelName + " " + metrics.name(), metrics.recallAtK(),
          exact ? MIN_HALF_PASSAGE_RECALL : MIN_HALF_PASSAGE_QUANTIZED_RECALL));
      reports.add(EvalReport.atLeast("halfPassage.mrr", DATASET,
          modelName + " " + metrics.name(), metrics.mrr(), EvalRuns.RECORDED));
    }
    for (final SearchEvaluator.RetrievalMetrics metrics : report.definitionToHeadword()) {
      reports.add(EvalReport.atLeast("definitionToHeadword.mrr", DATASET,
          modelName + " " + metrics.name(), metrics.mrr(), MIN_DEFINITION_MRR));
    }
    reports.add(EvalReport.atLeast("exact.qps", DATASET, modelName,
        report.flat().queriesPerSecond(), EvalRuns.RECORDED));
    reports.add(EvalReport.atLeast("turboquant.qps", DATASET, modelName,
        report.quantized().queriesPerSecond(), EvalRuns.RECORDED));
    reports.add(EvalReport.atLeast("passages.indexed", DATASET, modelName,
        report.indexedPassageCount(), 1.0));
    return reports;
  }

  /**
   * Writes the fixture model as a WordPiece model directory: {@code vocab.txt}, a
   * {@code model.safetensors} with one {@code F32} matrix, and the two configuration files.
   *
   * @param directory The model directory.
   * @throws IOException Thrown if a file cannot be written.
   */
  static void writeFixtureModel(Path directory) throws IOException {
    Files.write(directory.resolve("vocab.txt"), FIXTURE_VOCABULARY, StandardCharsets.UTF_8);
    final int rows = FIXTURE_ROWS.length;
    final int columns = FIXTURE_ROWS[0].length;
    final byte[] header = ("{\"embeddings\":{\"dtype\":\"F32\",\"shape\":[" + rows + ","
        + columns + "],\"data_offsets\":[0," + rows * columns * Float.BYTES + "]}}")
        .getBytes(StandardCharsets.UTF_8);
    final ByteBuffer file = ByteBuffer.allocate(Long.BYTES + header.length
        + rows * columns * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    file.putLong(header.length).put(header);
    for (final float[] row : FIXTURE_ROWS) {
      for (final float value : row) {
        file.putFloat(value);
      }
    }
    Files.write(directory.resolve("model.safetensors"), file.array());
    Files.writeString(directory.resolve("config.json"),
        "{\"model_type\":\"model2vec\",\"normalize\":false}", StandardCharsets.UTF_8);
    Files.writeString(directory.resolve("tokenizer_config.json"), "{\"do_lower_case\":true}",
        StandardCharsets.UTF_8);
  }
}
