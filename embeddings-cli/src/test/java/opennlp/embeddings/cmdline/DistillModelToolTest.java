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
package opennlp.embeddings.cmdline;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.embeddings.CommandLineFixtures;
import opennlp.embeddings.StaticEmbeddingModel;
import opennlp.tools.cmdline.TerminateToolException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link DistillModelTool} on a local teacher whose ONNX graph looks up a fixed vector per token
 * id: what it prints and writes, and the exit code and message of each failure, which the
 * dispatcher passes to the user.
 */
class DistillModelToolTest {

  /** The provider lookup property that pins the teacher encoder provider by name. */
  private static final String TEACHER_PROVIDER_PROPERTY =
      "opennlp.provider.opennlp.embeddings.spi.TeacherEncoderProvider";

  private final ToolConsole console = new ToolConsole();

  /**
   * Runs the tool and returns how it terminated.
   *
   * @param args The tool arguments.
   * @return The exception that ended the run.
   */
  private TerminateToolException terminate(String... args) {
    return assertThrows(TerminateToolException.class, () -> new DistillModelTool().run(args));
  }

  @Test
  void testRejectsAMissingTermFileBeforeTheTeacher(@TempDir Path dir) {
    final Path terms = dir.resolve("missing.tsv");

    final TerminateToolException e = terminate("-teacher", dir.toString(),
        "-out", dir.resolve("model").toString(), "-terms", terms.toString());

    assertEquals(-1, e.getCode());
    assertEquals("The term file does not exist! Path: " + terms.toAbsolutePath(), e.getMessage());
  }

  @Test
  void testRejectsATermFileThatIsADirectory(@TempDir Path dir) {
    final TerminateToolException e = terminate("-teacher", dir.toString(),
        "-out", dir.resolve("model").toString(), "-terms", dir.toString());

    assertEquals(-1, e.getCode());
    assertEquals("The term file is a directory! Path: " + dir.toAbsolutePath(), e.getMessage());
  }

  @Test
  void testRejectsATermFileThatIsNotUtf8(@TempDir Path dir) throws IOException {
    final Path terms = Files.write(dir.resolve("terms.tsv"), new byte[] {'t', 'e', 'a', '\n',
        (byte) 0xFF, (byte) 0xFE, '\n'});

    final TerminateToolException e = terminate("-teacher", dir.toString(),
        "-out", dir.resolve("model").toString(), "-terms", terms.toString());

    assertEquals(1, e.getCode());
    assertEquals("The term file is not valid UTF-8! Path: " + terms.toAbsolutePath(),
        e.getMessage());
  }

  @Test
  void testTermFileSkipsAByteOrderMark(@TempDir Path dir) throws IOException {
    final Path terms = Files.writeString(dir.resolve("terms.tsv"), "﻿\nalpha\n",
        StandardCharsets.UTF_8);

    assertEquals(List.of("alpha"), new DistillModelTool().readTerms(terms));
  }

  /**
   * {@return argument lists the parser rejects, each with the error the help follows}
   */
  static Stream<Arguments> rejectedArguments() {
    return Stream.of(
        Arguments.of(List.of("-out", "model"), "Missing mandatory parameter: -teacher"),
        Arguments.of(List.of("-teacher", "teacher"), "Missing mandatory parameter: -out"),
        Arguments.of(List.of("-teacher"), "Number of parameters must be always be even"),
        Arguments.of(List.of("-teacher", "teacher", "-model", "model"),
            "Missing mandatory parameter: -out, unrecognized parameters encountered: [-model]"),
        Arguments.of(List.of("-teacher", "teacher", "-out", "model", "-pcaDim", "2"),
            "Unrecognized parameters encountered: [-pcaDim]"));
  }

  @ParameterizedTest
  @MethodSource("rejectedArguments")
  void testRejectsInvalidArgumentsWithTheHelp(List<String> args, String error) {
    final TerminateToolException e = terminate(args.toArray(new String[0]));

    assertEquals(1, e.getCode());
    assertEquals(error + "\n" + new DistillModelTool().getHelp(), e.getMessage());
  }

  @Test
  void testRejectsAComponentCountThatIsNotAnInteger() {
    final TerminateToolException e =
        terminate("-teacher", "teacher", "-out", "model", "-pcaDims", "many");

    assertEquals(1, e.getCode());
    assertEquals("Invalid argument: -pcaDims many \nValue must be an integer!", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"0", "-3"})
  void testRejectsAComponentCountThatIsNotPositive(String pcaDims, @TempDir Path dir)
      throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));

    final TerminateToolException e = terminate("-teacher", teacher.toString(),
        "-out", dir.resolve("model").toString(), "-pcaDims", pcaDims);

    assertEquals(1, e.getCode());
    assertEquals("pcaDims must be positive", e.getMessage());
  }

  @Test
  void testRejectsAnOutputPathThatIsAFile(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    final Path file = Files.writeString(dir.resolve("model"), "");

    final TerminateToolException e =
        terminate("-teacher", teacher.toString(), "-out", file.toString());

    assertEquals(1, e.getCode());
    assertEquals("outputDirectory must be a directory or not exist: " + file, e.getMessage());
  }

  @Test
  void testRejectsTheTeacherDirectoryAsTheOutput(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));

    final TerminateToolException e =
        terminate("-teacher", teacher.toString(), "-out", teacher.toString());

    assertEquals(1, e.getCode());
    assertEquals("outputDirectory must differ from teacherDirectory", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"no-such-teacher", "org/model/extra"})
  void testRejectsATeacherThatIsNeitherADirectoryNorAModelId(String teacher, @TempDir Path dir) {
    final TerminateToolException e =
        terminate("-teacher", teacher, "-out", dir.resolve("model").toString());

    assertEquals(1, e.getCode());
    assertEquals("Teacher '" + teacher + "' is neither a local directory nor a Hugging Face "
        + "model id (expected 'org/model' or 'org/model@revision')", e.getMessage());
  }

  @Test
  void testRejectsATeacherDirectoryWithoutAnOnnxGraph(@TempDir Path dir) {
    final TerminateToolException e =
        terminate("-teacher", dir.toString(), "-out", dir.resolve("model").toString());

    assertEquals(1, e.getCode());
    assertEquals("Teacher directory " + dir + " has no onnx/model.onnx; the distillation runs "
        + "the teacher's ONNX export, which sentence-transformers ship on the Hugging Face hub",
        e.getMessage());
  }

  @Test
  void testRejectsAMalformedTeacherTokenizer(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    Files.writeString(teacher.resolve("tokenizer.json"), "{");

    final TerminateToolException e =
        terminate("-teacher", teacher.toString(), "-out", dir.resolve("model").toString());

    assertEquals(1, e.getCode());
    assertEquals("Malformed tokenizer.json at offset 1: Unexpected end of input", e.getMessage());
  }

  @Test
  void testReportsAnUnloadableOnnxGraphAsAnIoError(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    final Path graph = Files.writeString(teacher.resolve("onnx").resolve("model.onnx"), "graph");

    final TerminateToolException e =
        terminate("-teacher", teacher.toString(), "-out", dir.resolve("model").toString());

    assertEquals(-1, e.getCode());
    assertEquals("IO error while distilling: Cannot load the ONNX model " + graph,
        e.getMessage());
  }

  @Test
  void testReportsAFailingTeacherAndWritesNothing(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeFailingTeacher(dir.resolve("teacher"));
    final Path output = dir.resolve("model");

    final TerminateToolException e = terminate("-teacher", teacher.toString(),
        "-out", output.toString(), "-pcaDims", "1");

    assertEquals(-1, e.getCode());
    assertEquals("The teacher failed while distilling: ONNX output 'last_hidden_state' has "
        + "hidden dimension 3, expected 1 from the initial batch", e.getMessage());
    assertFalse(Files.exists(output));
  }

  @Test
  void testRejectsATeacherNoProviderSupports(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    System.setProperty(TEACHER_PROVIDER_PROPERTY, "absent");
    final TerminateToolException e;
    try {
      e = terminate("-teacher", teacher.toString(), "-out", dir.resolve("model").toString());
    } finally {
      System.clearProperty(TEACHER_PROVIDER_PROPERTY);
    }

    assertEquals(1, e.getCode());
    assertTrue(e.getMessage().startsWith("No available opennlp.embeddings.spi."
        + "TeacherEncoderProvider provider named 'absent' (" + TEACHER_PROVIDER_PROPERTY
        + ") supports "), e.getMessage());
    assertTrue(e.getMessage().endsWith("Installed: [onnx]"), e.getMessage());
  }

  /**
   * Runs the DistillModel example of the manual: a learned vocabulary TSV of two terms, and a
   * teacher of six vocabulary tokens after cleaning with a hidden dimension of 4.
   */
  @Test
  void testDistillsTermsAndPrintsTheSummaryLast(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    final Path terms = Files.writeString(dir.resolve("terms.tsv"),
        "coffee espresso\t12\tcorpus\ntea history\t5\tcorpus\n");
    final Path output = dir.resolve("static-model");

    final List<String> printed = console.run(new DistillModelTool(), "-teacher",
        teacher.toString(), "-out", output.toString(), "-pcaDims", "2", "-terms", terms.toString());

    assertEquals("Distilled and verified a WordPiece model: 6 rows plus 2 terms, 4d -> 2d, "
        + "PCA kept 100.0% of the variance", printed.get(printed.size() - 1));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(output);
    assertEquals(2, model.dimension());
    assertEquals(6, model.vocabularySize());
    assertEquals(2, model.termCount());
    assertEquals(List.of("coffee espresso", "tea history"),
        Files.readAllLines(output.resolve("terms.txt")));
  }

  /**
   * A teacher directory named by a relative path that climbs out of the working directory, as a
   * shell user writes it, is distilled like any other local directory.
   */
  @Test
  void testDistillsATeacherNamedByAPathWithAParentSegment(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    final Path relative = Path.of("").toAbsolutePath().relativize(teacher);

    final List<String> printed = console.run(new DistillModelTool(), "-teacher",
        relative.toString(), "-out", dir.resolve("static-model").toString(), "-pcaDims", "2");

    assertTrue(relative.startsWith(".."), relative.toString());
    assertEquals("Distilled and verified a WordPiece model: 6 rows, 4d -> 2d, "
        + "PCA kept 100.0% of the variance", printed.get(printed.size() - 1));
  }

  @Test
  void testCountsASingleTermInTheSingular(@TempDir Path dir) throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    final Path terms = Files.writeString(dir.resolve("terms.tsv"), "coffee espresso\n");

    final List<String> printed = console.run(new DistillModelTool(), "-teacher",
        teacher.toString(), "-out", dir.resolve("model").toString(), "-pcaDims", "2",
        "-terms", terms.toString());

    assertEquals("Distilled and verified a WordPiece model: 6 rows plus 1 term, 4d -> 2d, "
        + "PCA kept 100.0% of the variance", printed.get(printed.size() - 1));
  }

  @Test
  void testReplacesAnEarlierDistillationAndKeepsUnrelatedFiles(@TempDir Path dir)
      throws IOException {
    final Path teacher = CommandLineFixtures.writeLookupTeacher(dir.resolve("teacher"));
    final Path terms = Files.writeString(dir.resolve("terms.tsv"), "coffee espresso\n");
    final Path output = dir.resolve("model");
    console.run(new DistillModelTool(), "-teacher", teacher.toString(), "-out",
        output.toString(), "-pcaDims", "2", "-terms", terms.toString());
    final Path notes = Files.writeString(output.resolve("NOTES.md"), "kept");

    final List<String> printed = console.run(new DistillModelTool(), "-teacher",
        teacher.toString(), "-out", output.toString());

    assertEquals("Distilled and verified a WordPiece model: 6 rows, 4d -> 4d, "
        + "PCA kept 100.0% of the variance", printed.get(printed.size() - 1));
    assertEquals(4, StaticEmbeddingModel.load(output).dimension());
    assertFalse(Files.exists(output.resolve("terms.txt")));
    assertEquals("kept", Files.readString(notes));
  }
}
