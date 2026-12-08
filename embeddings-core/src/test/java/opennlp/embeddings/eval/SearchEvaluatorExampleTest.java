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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.embeddings.EmbeddingTestFixtures;
import opennlp.embeddings.StaticEmbeddingModel;
import opennlp.embeddings.corpus.CasePassage;
import opennlp.embeddings.corpus.DictionaryEntry;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Exercises the retrieval evaluation listing in {@code embeddings.xml}. */
class SearchEvaluatorExampleTest {

  /**
   * Evaluates a small model over three passages whose words it knows and a two-entry
   * dictionary. Each half passage repeats its passage's words, so both indexes rank every
   * passage first for its own half.
   *
   * @param base The temporary working directory.
   * @throws IOException Thrown if a file cannot be written or read.
   */
  @Test
  void testEvaluateAndWriteTheReports(@TempDir Path base) throws IOException {
    final Path modelDirectory = Files.createDirectory(base.resolve("model"));
    EmbeddingTestFixtures.writeAnalogyDirectory(modelDirectory);
    CasePassage.writeJsonl(List.of(
        new CasePassage("royal", "King v. Queen", "1 U.S. 1", "1900-01-01", "1",
            "king queen king queen"),
        new CasePassage("people", "Man v. Woman", "1 U.S. 2", "1900-01-02", "1",
            "man woman man woman"),
        new CasePassage("orchard", "In re Apple", "1 U.S. 3", "1900-01-03", "1",
            "apple apple apple apple")), base.resolve("passages.jsonl"));
    DictionaryEntry.writeTsv(List.of(
        new DictionaryEntry("KING", "royal man on the throne, a king"),
        new DictionaryEntry("APPLE", "an apple, a fruit")), base.resolve("dictionary.tsv"));

    // The listing, with its paths under the working directory.
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(modelDirectory);
    final List<CasePassage> passages = CasePassage.readJsonl(base.resolve("passages.jsonl"));
    final List<DictionaryEntry> dictionary =
        DictionaryEntry.readTsv(base.resolve("dictionary.tsv"));

    final SearchEvaluator.Report report =
        SearchEvaluator.run(model, passages, dictionary, 4, 42L, 10);
    final SearchEvaluator.RetrievalMetrics exact = report.halfPassage().get(0);
    final double mrr = exact.mrr();

    Files.writeString(base.resolve("report.md"), report.toMarkdown());
    Files.writeString(base.resolve("report.tsv"), report.toTsv());

    assertEquals("exact", exact.name());
    assertEquals("turboquant", report.halfPassage().get(1).name());
    assertEquals(3, exact.queries());
    assertEquals(1.0, mrr);
    assertTrue(Files.readString(base.resolve("report.md"))
        .startsWith("# Vector search evaluation\n"));
    assertTrue(Files.readString(base.resolve("report.tsv"))
        .contains("halfPassage.exact.mrr\t1.000\n"));
  }
}
