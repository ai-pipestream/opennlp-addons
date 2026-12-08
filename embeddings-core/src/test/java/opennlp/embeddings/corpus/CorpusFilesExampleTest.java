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
package opennlp.embeddings.corpus;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Exercises the corpus file listing in {@code embeddings.xml}. */
class CorpusFilesExampleTest {

  /**
   * Normalizes a one-page dictionary and a one-case volume, then learns their vocabulary. The
   * case text holds "habeas corpus" and "writ" twice each, both dictionary terms, and "the"
   * twice; every other word once.
   *
   * @param base The temporary working directory.
   * @throws IOException Thrown if a file cannot be written or read.
   */
  @Test
  void testNormalizeAndLearnTheVocabulary(@TempDir Path base) throws IOException {
    final Path bouvier = Files.createDirectories(base.resolve("raw/bouvier"));
    Files.writeString(bouvier.resolve("bouvier_h.htm"),
        "<p><b>HABEAS CORPUS</b>, a writ to bring a person before a court.</p>\n"
            + "<p><b>WRIT</b>, a written order issued by a court.</p>\n");
    final Path us = Files.createDirectories(base.resolve("raw/us"));
    CapVolumeReaderTest.zip(us, "200.zip", CapVolumeReaderTest.caseJson(11, "Alder v. Birch",
        "[{\"type\": \"official\", \"cite\": \"200 U.S. 1\"}]",
        "The writ of habeas corpus issued.\nThe writ was returned and habeas corpus denied."));

    // The listing, with its paths under the working directory.
    final List<DictionaryEntry> dictionary = BouvierDictionaryParser.parseDirectory(
        base.resolve("raw/bouvier"));
    DictionaryEntry.writeTsv(dictionary, base.resolve("dictionary.tsv"));

    final List<CasePassage> passages = CapVolumeReader.read(base.resolve("raw/us/200.zip"));
    CasePassage.writeJsonl(passages, base.resolve("passages.jsonl"));

    final List<String> headwords = dictionary.stream().map(DictionaryEntry::headword).toList();
    final List<String> texts = passages.stream().map(CasePassage::text).toList();
    final List<TermCount> vocabulary = new VocabularyLearner(2, 50_000).learn(texts, headwords);
    TermCount.writeTsv(vocabulary, base.resolve("vocabulary.tsv"));

    assertEquals(List.of("HABEAS CORPUS", "WRIT"),
        DictionaryEntry.readTsv(base.resolve("dictionary.tsv")).stream()
            .map(DictionaryEntry::headword).toList());
    assertEquals(List.of(new CasePassage("11-0-0", "Alder v. Birch", "200 U.S. 1",
            "1906-01-02", "200",
            "The writ of habeas corpus issued. The writ was returned and habeas corpus denied.")),
        CasePassage.readJsonl(base.resolve("passages.jsonl")));
    assertEquals(List.of(
            new TermCount("habeas corpus", 2, true),
            new TermCount("writ", 2, true),
            new TermCount("the", 2, false)),
        TermCount.readTsv(base.resolve("vocabulary.tsv")));
  }
}
