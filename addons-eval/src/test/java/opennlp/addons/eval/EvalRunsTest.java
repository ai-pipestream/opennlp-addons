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
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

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
}
