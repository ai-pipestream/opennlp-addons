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
package opennlp.addons.eval.subword;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.addons.eval.EvalReport;
import opennlp.addons.eval.EvalRuns;
import opennlp.subword.sentencepiece.SentencePieceTokenizer;
import opennlp.tools.tokenize.SubwordPiece;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Checks {@link SentencePieceTokenizer} against the reference SentencePiece implementation on
 * real pre-trained models, piece by piece.
 *
 * <p>Data: {@code <eval root>/sentencepiece/} holds {@code <name>.model} files with sibling
 * {@code <name>.fixtures.tsv} files written by the {@code gen_real_fixtures.py} script of the
 * subword test resources: one line per input with the input, the piece count, four columns
 * per piece (content, id, start, end) and the normalized form, escaped as that script writes
 * them. A model without fixtures is left out with a message and the other models are still
 * checked; the test is skipped when no model has fixtures.</p>
 *
 * <p>The threshold is exact parity: every fixture of every model must match in pieces, ids,
 * spans and normalized form. The fixture reader here reads the format of the one in the
 * subword test tree, which is not on the compile path of this module, and rejects a
 * malformed line with the file and line; moving a reader into subword's main code is listed
 * as a follow-up in the README.</p>
 */
class SentencePieceParityEvalTest {

  static final String DATASET = "sentencepiece";
  static final String MODEL_SUFFIX = ".model";
  static final String FIXTURES_SUFFIX = ".fixtures.tsv";

  /** How to get the data, for the skip messages. */
  static final String SOURCE = "copy pre-trained SentencePiece " + MODEL_SUFFIX
      + " files there and write a " + FIXTURES_SUFFIX + " file next to each with "
      + "subword/src/test/resources/opennlp/subword/sentencepiece/gen_real_fixtures.py";

  /** The columns of a line without pieces: the input, the piece count, the normalized form. */
  static final int FIXED_COLUMNS = 3;

  /** The columns of one piece: content, id, start, end. */
  static final int COLUMNS_PER_PIECE = 4;

  /** The fixture count below which a file counts as truncated. */
  static final int MIN_FIXTURES = 30;

  /** One fixture line: the input, the expected pieces and the expected normalized form. */
  record Fixture(String input, List<SubwordPiece> pieces, String normalized) {
  }

  @Test
  void testRealModelParity() throws IOException {
    EvalRuns.finish(DATASET,
        evaluate(EvalRuns.assumeDirectory(EvalRuns.DATA.dataset(DATASET), SOURCE)));
  }

  @Test
  void testFixtureModelHasFullParity(@TempDir Path root) throws IOException {
    final String model = "tiny-unigram-identity.model";
    assertEquals(List.of(
        EvalReport.atLeast("fixtures", DATASET, model, 40, MIN_FIXTURES),
        EvalReport.atLeast("piece.parity", DATASET, model, 1.0, 1.0),
        EvalReport.atLeast("normalized.parity", DATASET, model, 1.0, 1.0)),
        evaluate(EvalRuns.fixtures(root).dataset(DATASET)));
  }

  @Test
  void testModelWithoutFixturesIsLeftOut(@TempDir Path root) throws IOException {
    final Path dataset = EvalRuns.fixtures(root).dataset(DATASET);
    final String model = "tiny-unigram-identity.model";
    Files.copy(dataset.resolve(model), dataset.resolve("a-without-fixtures.model"));
    final List<EvalReport> reports = assertDoesNotThrow(() -> evaluate(dataset));
    assertEquals(List.of(
        EvalReport.atLeast("fixtures", DATASET, model, 40, MIN_FIXTURES),
        EvalReport.atLeast("piece.parity", DATASET, model, 1.0, 1.0),
        EvalReport.atLeast("normalized.parity", DATASET, model, 1.0, 1.0)), reports);
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "abc|expected at least 3 columns, found 1",
      "a\tx\t\\e|piece count is not a number: x",
      "a\t-1\t\\e|piece count is negative: -1",
      "a\t1\tp\t5\t0\t\\e|expected 3 + 4 * 1 = 7 columns, found 6",
      "a\t0\t\\e\textra|expected 3 + 4 * 0 = 3 columns, found 4",
      "a\t1\tp\tx\t0\t1\t\\e|id of piece 0 is not a number: x",
      "a\t1\tp\t5\t1\t0\t\\e|piece 0 is invalid: end must be at least start",
      "a\\q\t0\t\\e|unknown escape \\q in cell: a\\q",
      "a\\\t0\t\\e|escape at the end of cell: a\\"})
  void testRejectsMalformedFixtureLines(String line, String reason, @TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("m.fixtures.tsv");
    Files.writeString(file, "\\e\t0\t\\e\n" + line + "\n", StandardCharsets.UTF_8);
    assertEquals(file + ", line 2: " + reason,
        assertThrows(InvalidFormatException.class, () -> readFixtures(file)).getMessage());
  }

  @Test
  void testFixtureFileMayStartWithAByteOrderMark(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("m.fixtures.tsv");
    Files.writeString(file, "\ufeff\\e\t0\t\\e\n", StandardCharsets.UTF_8);
    assertEquals(List.of(new Fixture("", List.of(), "")), readFixtures(file));
  }

  /**
   * Checks every model in a directory against its fixtures. A model without a fixtures file is
   * left out with a message on standard output; when no model has one, the calling test is
   * skipped.
   *
   * @param dataset The directory with the models and their fixture files.
   * @return Three reports per checked model: the fixture count, the piece parity and the
   *         normalized parity, models in file name order.
   * @throws IOException Thrown if a model or fixture file cannot be read.
   */
  static List<EvalReport> evaluate(Path dataset) throws IOException {
    final List<Path> models = new ArrayList<>();
    try (Stream<Path> files = Files.list(dataset)) {
      files.filter(f -> f.getFileName().toString().endsWith(MODEL_SUFFIX)).sorted()
          .forEach(models::add);
    }
    final List<EvalReport> reports = new ArrayList<>();
    for (final Path model : models) {
      final String name = model.getFileName().toString();
      final Path fixturesFile = dataset.resolve(
          name.substring(0, name.length() - MODEL_SUFFIX.length()) + FIXTURES_SUFFIX);
      if (!Files.isRegularFile(fixturesFile)) {
        System.out.println("[" + DATASET + "] " + EvalRuns.SKIPPED + "no fixtures for " + model
            + ", expected " + fixturesFile);
        continue;
      }
      final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(model);
      final List<Fixture> fixtures = readFixtures(fixturesFile);
      int pieceMatches = 0;
      int normalizedMatches = 0;
      for (final Fixture fixture : fixtures) {
        if (fixture.pieces().equals(tokenizer.encode(fixture.input()))) {
          pieceMatches++;
        }
        if (fixture.normalized().contentEquals(tokenizer.normalize(fixture.input()))) {
          normalizedMatches++;
        }
      }
      reports.add(EvalReport.atLeast("fixtures", DATASET, name, fixtures.size(), MIN_FIXTURES));
      reports.add(EvalReport.atLeast("piece.parity", DATASET, name,
          share(pieceMatches, fixtures.size()), 1.0));
      reports.add(EvalReport.atLeast("normalized.parity", DATASET, name,
          share(normalizedMatches, fixtures.size()), 1.0));
    }
    assumeTrue(!reports.isEmpty(), EvalRuns.SKIPPED + "no " + MODEL_SUFFIX + " file in "
        + dataset + " has a " + FIXTURES_SUFFIX + " file next to it; " + SOURCE);
    return reports;
  }

  /** {@return the share of matches, {@code 0} when there are no fixtures} */
  private static double share(int matches, int total) {
    return total == 0 ? 0.0 : (double) matches / total;
  }

  /**
   * Reads a fixture file. Empty lines are skipped and a byte order mark at the start of the
   * file is ignored.
   *
   * @param file The fixture file.
   * @return The fixtures in file order.
   * @throws InvalidFormatException Thrown if a line does not have the column count its piece
   *                                count requires, a number column is not a number, a piece is
   *                                invalid, or a cell holds an unknown or incomplete escape.
   * @throws IOException Thrown if the file cannot be read.
   */
  static List<Fixture> readFixtures(Path file) throws IOException {
    final List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
    final List<Fixture> fixtures = new ArrayList<>(lines.size());
    for (int n = 0; n < lines.size(); n++) {
      final String line = n == 0 ? StringUtil.stripByteOrderMark(lines.get(n)) : lines.get(n);
      if (line.isEmpty()) {
        continue;
      }
      final String context = file + ", line " + (n + 1) + ": ";
      final String[] cols = StringUtil.split(line, '\t', -1);
      if (cols.length < FIXED_COLUMNS) {
        throw new InvalidFormatException(context + "expected at least " + FIXED_COLUMNS
            + " columns, found " + cols.length);
      }
      final int count = number(cols[1], "piece count", context);
      if (count < 0) {
        throw new InvalidFormatException(context + "piece count is negative: " + count);
      }
      final long expected = FIXED_COLUMNS + (long) COLUMNS_PER_PIECE * count;
      if (cols.length != expected) {
        throw new InvalidFormatException(context + "expected " + FIXED_COLUMNS + " + "
            + COLUMNS_PER_PIECE + " * " + count + " = " + expected + " columns, found "
            + cols.length);
      }
      final List<SubwordPiece> pieces = new ArrayList<>(count);
      for (int i = 0; i < count; i++) {
        final int first = 2 + i * COLUMNS_PER_PIECE;
        final String content = unescape(cols[first], context);
        final int id = number(cols[first + 1], "id of piece " + i, context);
        final int start = number(cols[first + 2], "start of piece " + i, context);
        final int end = number(cols[first + 3], "end of piece " + i, context);
        try {
          pieces.add(new SubwordPiece(content, id, start, end));
        } catch (IllegalArgumentException e) {
          throw new InvalidFormatException(context + "piece " + i + " is invalid: "
              + e.getMessage(), e);
        }
      }
      fixtures.add(new Fixture(unescape(cols[0], context), pieces,
          unescape(cols[cols.length - 1], context)));
    }
    return fixtures;
  }

  /**
   * Reads a number column.
   *
   * @param cell The cell.
   * @param what The column name for the error message.
   * @param context The file and line prefix for the error message.
   * @return The number.
   * @throws InvalidFormatException Thrown if the cell is not a decimal integer.
   */
  private static int number(String cell, String what, String context)
      throws InvalidFormatException {
    try {
      return Integer.parseInt(cell);
    } catch (NumberFormatException e) {
      throw new InvalidFormatException(context + what + " is not a number: " + cell, e);
    }
  }

  /**
   * Reverses the fixture escaping: {@code \t \n \r} are the controls, {@code \s} a space,
   * {@code \d} U+2014, {@code \e} the empty value and {@code \\} a backslash.
   *
   * @param cell The escaped cell.
   * @param context The file and line prefix for the error message.
   * @return The cell text.
   * @throws InvalidFormatException Thrown if the cell holds an unknown escape or ends in a
   *                                backslash that escapes nothing.
   */
  private static String unescape(String cell, String context) throws InvalidFormatException {
    final StringBuilder out = new StringBuilder(cell.length());
    for (int i = 0; i < cell.length(); i++) {
      final char c = cell.charAt(i);
      if (c != '\\') {
        out.append(c);
        continue;
      }
      i++;
      if (i == cell.length()) {
        throw new InvalidFormatException(context + "escape at the end of cell: " + cell);
      }
      switch (cell.charAt(i)) {
        case 't' -> out.append('\t');
        case 'n' -> out.append('\n');
        case 'r' -> out.append('\r');
        case 's' -> out.append(' ');
        case 'd' -> out.appendCodePoint(0x2014);
        case 'e' -> {
          // The empty value adds no text.
        }
        case '\\' -> out.append('\\');
        default -> throw new InvalidFormatException(context + "unknown escape \\"
            + cell.charAt(i) + " in cell: " + cell);
      }
    }
    return out.toString();
  }
}
