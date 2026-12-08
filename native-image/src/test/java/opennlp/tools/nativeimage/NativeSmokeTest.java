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

package opennlp.tools.nativeimage;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the parts of {@link NativeSmoke} that need no model on the JVM: the argument handling,
 * the failure report and the checks of the bundled resources, whose expected values the image
 * run relies on.
 */
public class NativeSmokeTest {

  private static final String[] MODELS = {NativeSmoke.SENTENCE_MODEL, NativeSmoke.TOKENIZER_MODEL,
      NativeSmoke.POS_MODEL, NativeSmoke.NER_MODEL};

  private final ByteArrayOutputStream out = new ByteArrayOutputStream();

  private final ByteArrayOutputStream err = new ByteArrayOutputStream();

  private int run(String... args) {
    return NativeSmoke.run(args, new PrintStream(out, true, StandardCharsets.UTF_8),
        new PrintStream(err, true, StandardCharsets.UTF_8));
  }

  private String out() {
    return out.toString(StandardCharsets.UTF_8);
  }

  private String err() {
    return err.toString(StandardCharsets.UTF_8);
  }

  static Stream<Arguments> wrongArgumentCounts() {
    return Stream.of(Arguments.of((Object) new String[0]),
        Arguments.of((Object) new String[] {"models", "more"}));
  }

  @ParameterizedTest
  @MethodSource("wrongArgumentCounts")
  void testWrongArgumentCountPrintsUsage(String[] args) {
    assertEquals(NativeSmoke.EXIT_USAGE, run(args));
    assertEquals(NativeSmoke.USAGE + System.lineSeparator(), err());
    assertEquals("", out());
  }

  @ParameterizedTest
  @ValueSource(strings = {"", " ", "\u2003"})
  void testBlankDirectoryPrintsUsage(String dir) {
    assertEquals(NativeSmoke.EXIT_USAGE, run(dir));
    assertEquals(NativeSmoke.USAGE + System.lineSeparator(), err());
    assertEquals("", out());
  }

  @Test
  void testMissingDirectoryIsAUsageError(@TempDir Path parent) {
    final Path dir = parent.resolve("absent");
    assertEquals(NativeSmoke.EXIT_USAGE, run(dir.toString()));
    assertEquals("no model directory at " + dir.toAbsolutePath() + System.lineSeparator(), err());
    assertEquals("", out());
  }

  @Test
  void testFileInsteadOfDirectoryIsAUsageError(@TempDir Path parent) throws IOException {
    final Path file = Files.createFile(parent.resolve(NativeSmoke.SENTENCE_MODEL));
    assertEquals(NativeSmoke.EXIT_USAGE, run(file.toString()));
    assertEquals("no model directory at " + file.toAbsolutePath() + System.lineSeparator(), err());
  }

  @Test
  void testMissingModelFilesAreListedTogether(@TempDir Path dir) throws IOException {
    Files.createFile(dir.resolve(NativeSmoke.SENTENCE_MODEL));
    Files.createFile(dir.resolve(NativeSmoke.POS_MODEL));
    assertEquals(NativeSmoke.EXIT_USAGE, run(dir.toString()));
    assertEquals("missing model files in " + dir.toAbsolutePath() + ": "
        + NativeSmoke.TOKENIZER_MODEL + ", " + NativeSmoke.NER_MODEL + System.lineSeparator(), err());
    assertEquals("", out());
  }

  @Test
  void testUnreadableModelIsReportedAsFailure(@TempDir Path dir) throws IOException {
    for (String model : MODELS) {
      Files.createFile(dir.resolve(model));
    }
    assertEquals(NativeSmoke.EXIT_FAILED, run(dir.toString()));
    // one FAIL line for the exception, whose stack trace goes to the error stream
    assertTrue(out().startsWith(NativeSmoke.FAIL + "exception: "), out());
    assertEquals(out().length() - System.lineSeparator().length(),
        out().indexOf(System.lineSeparator()), out());
    assertTrue(err().contains(NativeSmoke.class.getName() + ".run"), err());
  }

  @Test
  void testBundledResourceChecksPassOnTheJvm() {
    final List<String> failures = new ArrayList<>();
    NativeSmoke.checkBundledResources(failures,
        new PrintStream(out, true, StandardCharsets.UTF_8));
    assertEquals(List.of(), failures);
    assertEquals("stems: talo, main" + System.lineSeparator(), out());
  }
}
