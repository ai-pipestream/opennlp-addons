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
package opennlp.addons.eval;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.opentest4j.TestAbortedException;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class EvalRunsTest {

  @ParameterizedTest
  @ValueSource(strings = {"\n", "\r\n"})
  void testFixtureCopiesLeaveTheLicenseHeaderOut(String lineEnd) {
    final String body = "a\tb" + lineEnd + "c" + lineEnd;
    final String fixture = EvalRuns.LICENSE_HEADER + lineEnd + "# contributor license" + lineEnd
        + "#" + lineEnd + lineEnd + body;
    assertEquals(body, new String(
        EvalRuns.withoutLicenseHeader(fixture.getBytes(StandardCharsets.UTF_8)),
        StandardCharsets.UTF_8));
  }

  @ParameterizedTest
  @ValueSource(strings = {"# newdoc id = d1\n1\tMary\n", "\\e\t0\t\\e\n", ""})
  void testFixtureCopiesKeepFilesWithoutTheHeader(String content) {
    final byte[] bytes = content.getBytes(StandardCharsets.UTF_8);
    assertEquals(content, new String(EvalRuns.withoutLicenseHeader(bytes),
        StandardCharsets.UTF_8));
  }

  @Test
  void testFixtureRootHasTheEvalLayout(@TempDir Path directory) throws IOException {
    final EvalData fixtures = EvalRuns.fixtures(directory);
    assertEquals(directory, fixtures.root());
    assertFalse(Files.exists(fixtures.models()));
    final Path fixturesFile = fixtures.dataset("sentencepiece")
        .resolve("tiny-unigram-identity.fixtures.tsv");
    assertEquals("\\e\t0\t\\e", Files.readAllLines(fixturesFile, StandardCharsets.UTF_8).get(0));
  }

  @Test
  void testSkipNamesTheMissingDirectoryAndHowToGetIt(@TempDir Path directory) {
    final Path missing = directory.resolve("gap");
    final TestAbortedException e = assertThrows(TestAbortedException.class,
        () -> EvalRuns.assumeDirectory(missing, "download it from the dataset page"));
    assertEquals("Assumption failed: skipped: eval data directory not found: " + missing
        + " (set -Dopennlp.addons.eval.dir or OPENNLP_ADDONS_EVAL_DIR); "
        + "download it from the dataset page", e.getMessage());
  }

  @Test
  void testSkipNamesTheMissingFileAndHowToGetIt(@TempDir Path directory) {
    final Path missing = directory.resolve("gap-development.tsv");
    final TestAbortedException e = assertThrows(TestAbortedException.class,
        () -> EvalRuns.assumeFile(missing, "download it from the dataset page"));
    assertEquals("Assumption failed: skipped: eval file not found: " + missing
        + "; download it from the dataset page", e.getMessage());
  }

  @Test
  void testExistingDataIsReturned(@TempDir Path directory) throws IOException {
    final Path file = Files.writeString(directory.resolve("test.conllu"), "");
    assertSame(directory, EvalRuns.assumeDirectory(directory, "unused"));
    assertSame(file, EvalRuns.assumeFile(file, "unused"));
  }

  @Test
  void testADirectoryIsNotAFile(@TempDir Path directory) {
    assertThrows(TestAbortedException.class, () -> EvalRuns.assumeFile(directory, "unused"));
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "en-chunker.bin | https://downloads.sourceforge.net/project/opennlp/models-1.5/",
      "en-ner-person.bin | https://downloads.sourceforge.net/project/opennlp/models-1.5/",
      "opennlp-en-ud-ewt-tokens-1.3-2.5.4.bin | https://dlcdn.apache.org/opennlp/models/ud-models-1.3/"
  })
  void testSkipNamesTheMissingModelAndWhereToDownloadIt(String fileName, String source,
      @TempDir Path directory) throws IOException {
    final EvalData data = EvalRuns.fixtures(directory);
    final TestAbortedException e = assertThrows(TestAbortedException.class,
        () -> EvalRuns.assumeModels(data, fileName));
    final Path models = directory.resolve("models");
    assertEquals("Assumption failed: skipped: model not found: " + models.resolve(fileName)
        + "; download " + source + fileName + " into " + models, e.getMessage());
  }

  @Test
  void testSkipNamesTheFirstMissingModel(@TempDir Path directory) throws IOException {
    final EvalData data = EvalRuns.fixtures(directory);
    Files.createDirectories(data.models());
    Files.writeString(data.models().resolve("en-chunker.bin"), "");
    assertDoesNotThrow(() -> EvalRuns.assumeModels(data, "en-chunker.bin"));
    final TestAbortedException e = assertThrows(TestAbortedException.class,
        () -> EvalRuns.assumeModels(data, "en-chunker.bin", "en-pos-maxent.bin", "en-token.bin"));
    assertEquals("Assumption failed: skipped: model not found: "
        + data.models().resolve("en-pos-maxent.bin") + "; download "
        + "https://downloads.sourceforge.net/project/opennlp/models-1.5/en-pos-maxent.bin into "
        + data.models(), e.getMessage());
  }
}
