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
package opennlp.embeddings;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.embeddings.spi.TeacherEncoderProvider;
import opennlp.tools.embeddings.EmbeddingException;
import opennlp.tools.util.ext.Providers;
import opennlp.tools.util.ext.UnsatisfiedProviderException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The distillation pipeline of {@link ModelDistiller} with a lookup teacher in place of a
 * transformer: which sequences the teacher sees and in which batches, how its pooled vectors are
 * weighted and written, and what the written directory holds. The teacher is a
 * {@link LookupTeacherEncoder} found through {@link FakeTeacherEncoderProvider}, so no ONNX
 * Runtime is needed.
 */
class ModelDistillerTest {

  /** Model2Vec's SIF coefficient, the value the distiller weights with. */
  private static final double SIF = 1e-4;

  /** A hidden dimension of four, so a four-row table keeps the teacher's dimension. */
  private static final int DIMENSION = 4;

  /** Teacher ids 0 to 5, [PAD] [UNK] [CLS] [SEP] coffee tea: each content row is a unit axis. */
  private static final float[][] UNIT_TABLE = {
      {3, 0, 0, 0}, {0, 3, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 3, 0}, {0, 0, 0, 3}
  };

  private final List<String> progress = new ArrayList<>();

  /**
   * Writes the four-row teacher of {@link #UNIT_TABLE} and installs a lookup teacher for it.
   *
   * @param directory The teacher directory.
   * @param teacher   The teacher to install.
   * @return The teacher directory.
   * @throws IOException Thrown if a fixture file cannot be written.
   */
  private Path unitTeacher(Path directory, LookupTeacherEncoder teacher) throws IOException {
    DistillationFixtures.writeWordpieceTeacher(directory, List.of("coffee", "tea"));
    FakeTeacherEncoderProvider.install(directory, teacher);
    return directory;
  }

  /**
   * {@return a distiller that reports into {@link #progress} and finds the lookup teachers}
   *
   * @param pcaDims The PCA size.
   * @param scratch An empty directory for the provider lookup's service file.
   * @throws IOException Thrown if the service file cannot be written.
   */
  private ModelDistiller distiller(int pcaDims, Path scratch) throws IOException {
    return new ModelDistiller(pcaDims, progress::add, FakeTeacherEncoderProvider.providers(
        Files.createDirectories(scratch)));
  }

  @ParameterizedTest
  @ValueSource(ints = {0, -1, Integer.MIN_VALUE})
  void testRejectsANonPositivePcaDimension(int pcaDims) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(pcaDims, null));
    assertEquals("pcaDims must be positive", e.getMessage());
  }

  @Test
  void testRejectsNullEncoderProviders() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(1, null, null));
    assertEquals("encoders must not be null", e.getMessage());
  }

  @Test
  void testZipfWeightsFollowTheModel2vecFormula() {
    // Two rows: the Zipf distribution is over 1/2 and 1/3, normalized by their sum 5/6.
    final float[] weights = new ModelDistiller(1, null).zipfWeights(2, SIF);

    assertEquals(2, weights.length);
    assertEquals(SIF / (SIF + 0.6), weights[0], 1e-10);
    assertEquals(SIF / (SIF + 0.4), weights[1], 1e-10);
  }

  @Test
  void testZipfWeightsOfASingleRowUseTheWholeDistribution() {
    // One row takes all the probability mass, so p is 1 regardless of the harmonic sum.
    final float[] weights = new ModelDistiller(1, null).zipfWeights(1, SIF);

    assertEquals(1, weights.length);
    assertEquals(SIF / (SIF + 1.0), weights[0], 1e-10);
  }

  @ParameterizedTest
  @ValueSource(ints = {2, 3, 100, 1000})
  void testZipfWeightsDiscountEarlyRows(int rows) {
    final float[] weights = new ModelDistiller(1, null).zipfWeights(rows, SIF);

    assertEquals(rows, weights.length);
    // Frequent (early) tokens are down-weighted relative to rare (late) ones, and every weight is
    // a proper fraction: sif / (sif + p) with p in (0, 1].
    for (int i = 0; i < weights.length; i++) {
      assertTrue(weights[i] > 0 && weights[i] < 1, "row " + i + " has weight " + weights[i]);
      if (i > 0) {
        assertTrue(weights[i] > weights[i - 1],
            "row " + i + " (" + weights[i] + ") must outweigh row " + (i - 1) + " ("
                + weights[i - 1] + ")");
      }
    }
  }

  /**
   * The last of 1000 rows has probability (1/1001) / (1/2 + ... + 1/1001); the expected weight
   * was computed in exact rational arithmetic and rounded once.
   */
  @Test
  void testZipfWeightOfTheLastOfAThousandRows() {
    final float[] weights = new ModelDistiller(1, null).zipfWeights(1000, SIF);

    assertEquals(0.393680562837909, weights[999], 1e-7);
  }

  @Test
  void testRejectsANullTeacherDirectory(@TempDir Path dir) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(256, null).distill((Path) null, dir));
    assertEquals("teacherDirectory must not be null", e.getMessage());
  }

  @Test
  void testRejectsATeacherDirectoryThatIsNotADirectory(@TempDir Path dir) throws IOException {
    final Path file = Files.writeString(dir.resolve("teacher"), "not a directory");

    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(256, null).distill(file, dir.resolve("out")));
    assertEquals("Teacher directory does not exist or is not a directory: " + file,
        e.getMessage());
  }

  @Test
  void testRejectsANullOutputDirectory(@TempDir Path dir) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(256, null).distill(dir, null));
    assertEquals("outputDirectory must not be null", e.getMessage());
  }

  @Test
  void testRejectsATeacherDirectoryWithoutAGraph(@TempDir Path dir) throws IOException {
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(dir.resolve("teacher"),
        List.of("coffee"));

    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(256, null).distill(teacher, dir.resolve("out")));
    assertEquals("Teacher directory " + teacher + " has no onnx/model.onnx; the distillation "
        + "runs the teacher's ONNX export, which sentence-transformers ship on the Hugging Face "
        + "hub", e.getMessage());
    // Nothing may be written before the teacher is known to be usable.
    assertFalse(Files.exists(dir.resolve("out")), "the output directory must not be created");
  }

  @Test
  void testRejectsTheTeacherDirectoryAsItsOwnOutput(@TempDir Path dir) throws IOException {
    final Path teacher = unitTeacher(dir.resolve("teacher"), new LookupTeacherEncoder(UNIT_TABLE));
    final String tokenizer = Files.readString(teacher.resolve(ModelFileNames.TOKENIZER_JSON));
    final ModelDistiller distiller = distiller(1, dir.resolve("scratch"));

    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> distiller.distill(teacher, teacher));

    assertEquals("outputDirectory must differ from teacherDirectory", error.getMessage());
    assertEquals(tokenizer, Files.readString(teacher.resolve(ModelFileNames.TOKENIZER_JSON)));
    assertFalse(Files.exists(teacher.resolve(ModelFileNames.SAFETENSORS)));
  }

  /**
   * A bad output argument must be rejected before the teacher reference is resolved, so that a
   * mistyped command against a hub id does not download gigabytes first. The teachers here are
   * well-formed hub ids that would otherwise be fetched.
   */
  @ParameterizedTest
  @ValueSource(strings = {"BAAI/bge-m3", "sentence-transformers/all-MiniLM-L6-v2"})
  void testRejectsABadOutputBeforeResolvingAHubTeacher(String teacher, @TempDir Path dir)
      throws IOException {
    final Path file = Files.writeString(dir.resolve("model.txt"), "keep me");
    assertEquals("outputDirectory must not be null",
        assertThrows(IllegalArgumentException.class,
            () -> new ModelDistiller(256, null).distill(teacher, null)).getMessage());
    assertEquals("outputDirectory must be a directory or not exist: " + file,
        assertThrows(IllegalArgumentException.class,
            () -> new ModelDistiller(256, null).distill(teacher, file)).getMessage());
    assertEquals("keep me", Files.readString(file));
  }

  /**
   * Term arguments are validated before the teacher reference is resolved, so a bad term list
   * against a hub id fails before anything is downloaded.
   */
  @Test
  void testRejectsBadTermsBeforeResolvingAHubTeacher(@TempDir Path dir) {
    assertEquals("terms must not be null",
        assertThrows(IllegalArgumentException.class,
            () -> new ModelDistiller(256, null).distill("BAAI/bge-m3", dir.resolve("out"), null))
            .getMessage());
    assertEquals("terms[0] must not be null",
        assertThrows(IllegalArgumentException.class,
            () -> new ModelDistiller(256, null).distill("BAAI/bge-m3", dir.resolve("out"),
                Collections.singletonList(null))).getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"&", "!!", " . ", "\u3000"})
  void testRejectsATermWithoutALetterOrDigit(String term, @TempDir Path dir) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new ModelDistiller(256, null).distill("BAAI/bge-m3", dir.resolve("out"),
            List.of(term)));
    assertEquals("Term '" + term + "' has no letter or digit; it cannot be matched in text",
        e.getMessage());
  }

  /**
   * Files derived from an earlier distillation of another teacher are replaced, so that the
   * vocabulary, casing and tokenizer files describe the new matrix.
   */
  @Test
  void testReplacesFilesDerivedByAnEarlierDistillation(@TempDir Path dir) throws IOException {
    final Path output = Files.createDirectory(dir.resolve("output"));
    Files.write(output.resolve(ModelFileNames.VOCABULARY),
        List.of("[PAD]", "[UNK]", "stale", "rows"));
    Files.writeString(output.resolve(ModelFileNames.TOKENIZER_CONFIG),
        "{\"do_lower_case\":false}");
    for (final String name : ModelFileNames.SENTENCEPIECE_MODELS) {
      Files.writeString(output.resolve(name), "stale model");
    }

    final ModelDistiller.Result result = distiller(256, dir.resolve("scratch")).distill(
        unitTeacher(dir.resolve("teacher"), new LookupTeacherEncoder(UNIT_TABLE)), output);

    assertEquals("WordPiece", result.family());
    assertEquals(List.of("[PAD]", "[UNK]", "coffee", "tea"),
        Files.readAllLines(output.resolve(ModelFileNames.VOCABULARY)));
    assertEquals("{\n  \"do_lower_case\": true\n}\n",
        Files.readString(output.resolve(ModelFileNames.TOKENIZER_CONFIG)));
    for (final String name : ModelFileNames.SENTENCEPIECE_MODELS) {
      assertFalse(Files.exists(output.resolve(name)), name + " must not survive the new run");
    }
  }

  /**
   * Each surviving token reaches the teacher wrapped as {@code [CLS] token [SEP]}, the first one
   * alone and the rest in one batch, and its row is the teacher's mean-pooled vector scaled by
   * its Zipf weight. Four rows of dimension four leave nothing for the PCA to reduce, so the
   * written rows are the pooled vectors times the weights.
   */
  @Test
  void testWritesEachPooledTokenScaledByItsZipfWeight(@TempDir Path dir) throws IOException {
    final LookupTeacherEncoder teacher = new LookupTeacherEncoder(UNIT_TABLE);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(256, dir.resolve("scratch"))
        .distill(unitTeacher(dir.resolve("teacher"), teacher), output);

    assertEquals(new ModelDistiller.Result("WordPiece", 4, 0, DIMENSION, DIMENSION, 1.0), result);
    assertEquals(List.of(1, 3), teacher.batchSizes());
    assertArrayEquals(new long[][] {{2, 0, 3}}, teacher.batches().get(0));
    assertArrayEquals(new long[][] {{2, 1, 3}, {2, 4, 3}, {2, 5, 3}}, teacher.batches().get(1));
    assertEquals(1, teacher.closeCount());
    // The Zipf distribution over four rows is 1/(r + 2) normalized by 1/2 + 1/3 + 1/4 + 1/5,
    // which is 77/60, so row r has probability 60 / (77 (r + 2)).
    final double[] weights = {
        SIF / (SIF + 30.0 / 77), SIF / (SIF + 20.0 / 77), SIF / (SIF + 15.0 / 77),
        SIF / (SIF + 12.0 / 77)
    };
    final float[][] rows = DistillationFixtures.distilledRows(output);
    for (int row = 0; row < rows.length; row++) {
      for (int d = 0; d < DIMENSION; d++) {
        assertEquals(row == d ? weights[row] : 0, rows[row][d], 1e-9, "row " + row + ", " + d);
      }
    }
    assertEquals(List.of("[PAD]", "[UNK]", "coffee", "tea"),
        Files.readAllLines(output.resolve(ModelFileNames.VOCABULARY)));
  }

  /**
   * The written {@code config.json} mirrors Model2Vec's fields and, like Model2Vec, sets no
   * {@code max_length}: the loaded model pools up to the Model2Vec default of 512 tokens and
   * normalizes its vectors.
   */
  @Test
  void testWritesTheModel2VecConfigurationWithoutATokenLimit(@TempDir Path dir)
      throws IOException {
    final Path output = dir.resolve("output");
    distiller(256, dir.resolve("scratch"))
        .distill(unitTeacher(dir.resolve("teacher"), new LookupTeacherEncoder(UNIT_TABLE)),
            output);

    assertEquals("{\n"
        + "  \"model_type\": \"model2vec\",\n"
        + "  \"architectures\": [\"StaticModel\"],\n"
        + "  \"tokenizer_name\": \"teacher\",\n"
        + "  \"apply_pca\": 256,\n"
        + "  \"sif_coefficient\": 1.0E-4,\n"
        + "  \"hidden_dim\": 4,\n"
        + "  \"seq_length\": 1000000,\n"
        + "  \"normalize\": true,\n"
        + "  \"pooling\": \"mean\",\n"
        + "  \"embedding_dtype\": \"float32\"\n"
        + "}\n", Files.readString(output.resolve(ModelFileNames.CONFIG)));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(output);
    assertEquals(512, model.maxTokens());
    assertArrayEquals(new float[] {0, 0, 1, 0}, model.embed("coffee"), 1e-6f);
  }

  @Test
  void testRecordsTheCommitACachedTeacherWasDownloadedAt(@TempDir Path dir) throws IOException {
    final String commit = "0123456789abcdef0123456789abcdef01234567";
    final Path teacher = unitTeacher(dir.resolve("teacher"), new LookupTeacherEncoder(UNIT_TABLE));
    Files.writeString(teacher.resolve(HuggingFaceModelCache.REVISION_FILE), commit + "\n");
    final Path output = dir.resolve("output");

    distiller(256, dir.resolve("scratch")).distill(teacher, output);

    assertTrue(Files.readString(output.resolve(ModelFileNames.CONFIG))
        .contains("  \"teacher_revision\": \"" + commit + "\",\n"));
  }

  /**
   * The vocabulary runs through the teacher one row first, which tells the distiller the hidden
   * dimension, then in batches of 256 rows; progress is reported per phase and per batch.
   */
  @Test
  void testEncodesTheVocabularyInBatchesOf256(@TempDir Path dir) throws IOException {
    final List<String> content = new ArrayList<>();
    for (int i = 0; i < 300; i++) {
      content.add("token" + i);
    }
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(dir.resolve("teacher"), content);
    final LookupTeacherEncoder encoder =
        new LookupTeacherEncoder(DistillationFixtures.gaussianTable(304, DIMENSION, 3));
    FakeTeacherEncoderProvider.install(teacher, encoder);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(2, dir.resolve("scratch"))
        .distill(teacher, output);

    assertEquals(List.of(1, 256, 45), encoder.batchSizes());
    assertEquals(List.of(
        "Encoding 302 vocabulary tokens of " + teacher + " through its ONNX graph",
        "Encoded 257 / 302 vocabulary tokens",
        "Encoded 302 / 302 vocabulary tokens",
        "Reducing 302 x 4 to 2 principal components",
        "Writing and verifying the model directory " + output), progress);
    assertEquals(302, result.vocabularySize());
    assertEquals(2, result.dimension());
    assertTrue(result.explainedVarianceRatio() > 0 && result.explainedVarianceRatio() < 1,
        "two of four Gaussian dimensions keep part of the variance, got "
            + result.explainedVarianceRatio());
  }

  /**
   * Two distillations of one teacher write the same bytes: the PCA seed is fixed and nothing in
   * the output depends on the time or on iteration order of a hash table.
   */
  @Test
  void testTwoDistillationsWriteIdenticalFiles(@TempDir Path dir) throws IOException {
    final List<String> content = new ArrayList<>();
    for (int i = 0; i < 40; i++) {
      content.add("token" + i);
    }
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(dir.resolve("teacher"), content);
    FakeTeacherEncoderProvider.install(teacher,
        new LookupTeacherEncoder(DistillationFixtures.gaussianTable(44, 8, 5)));
    final ModelDistiller distiller = distiller(3, dir.resolve("scratch"));

    distiller.distill(teacher, dir.resolve("first"), List.of("token1 token2"));
    distiller.distill(teacher, dir.resolve("second"), List.of("token1 token2"));

    for (final String file : List.of(ModelFileNames.SAFETENSORS, ModelFileNames.TOKENIZER_JSON,
        ModelFileNames.CONFIG, ModelFileNames.VOCABULARY, ModelFileNames.TOKENIZER_CONFIG,
        ModelFileNames.TERMS)) {
      assertEquals(-1L, Files.mismatch(dir.resolve("first").resolve(file),
          dir.resolve("second").resolve(file)), file);
    }
  }

  /**
   * A NaN or infinite hidden state value becomes zero before the reduction, so one broken value
   * cannot poison the column means; the rest of its row is kept.
   */
  @ParameterizedTest
  @ValueSource(floats = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
  void testWritesANonFiniteTeacherValueAsZero(float value, @TempDir Path dir)
      throws IOException {
    final float[][] table = UNIT_TABLE.clone();
    table[4] = new float[] {0, value, 3, 0};
    final Path output = dir.resolve("output");

    distiller(256, dir.resolve("scratch"))
        .distill(unitTeacher(dir.resolve("teacher"), new LookupTeacherEncoder(table)), output);

    final float[][] rows = DistillationFixtures.distilledRows(output);
    assertArrayEquals(new float[] {0, 0, (float) (SIF / (SIF + 15.0 / 77)), 0}, rows[2], 1e-9f);
  }

  /**
   * A term is segmented by the teacher's own tokenizer, wrapped like a vocabulary token, and
   * encoded after the vocabulary; a term that is already a vocabulary token is dropped.
   */
  @Test
  void testEncodesTermsAfterTheVocabularyAndDropsVocabularyTokens(@TempDir Path dir)
      throws IOException {
    final LookupTeacherEncoder teacher = new LookupTeacherEncoder(UNIT_TABLE);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(256, dir.resolve("scratch")).distill(
        unitTeacher(dir.resolve("teacher"), teacher), output, List.of("Tea  Coffee", "coffee"));

    assertEquals(1, result.termCount());
    assertEquals(List.of(1, 3, 1), teacher.batchSizes());
    assertArrayEquals(new long[][] {{2, 5, 4, 3}}, teacher.batches().get(2));
    assertEquals(List.of("tea coffee"), Files.readAllLines(output.resolve(ModelFileNames.TERMS)));
    assertTrue(progress.contains("Dropped 1 terms already present as vocabulary tokens"),
        progress.toString());
  }

  /**
   * The teacher takes only batches of equal length, so terms are grouped by sequence length;
   * each pooled vector still lands in the row of its term. Seven rows of dimension eight leave
   * nothing for the PCA to reduce, so the written rows are the pooled vectors times the weights.
   */
  @Test
  void testGroupsTermsByLengthAndKeepsTheirRowOrder(@TempDir Path dir) throws IOException {
    final float[][] table = new float[6][8];
    for (int id = 0; id < UNIT_TABLE.length; id++) {
      System.arraycopy(UNIT_TABLE[id], 0, table[id], 0, DIMENSION);
    }
    final LookupTeacherEncoder teacher = new LookupTeacherEncoder(table);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(256, dir.resolve("scratch")).distill(
        unitTeacher(dir.resolve("teacher"), teacher), output,
        List.of("tea coffee tea", "coffee tea", "coffee coffee tea"));

    assertEquals(new ModelDistiller.Result("WordPiece", 4, 3, 8, 8, 1.0), result);
    assertEquals(List.of(1, 3, 1, 2), teacher.batchSizes());
    assertArrayEquals(new long[][] {{2, 4, 5, 3}}, teacher.batches().get(2));
    assertArrayEquals(new long[][] {{2, 5, 4, 5, 3}, {2, 4, 4, 5, 3}}, teacher.batches().get(3));
    // Seven rows: the Zipf normalizer is 1/2 + ... + 1/8 = 1443/840.
    final float[][] rows = DistillationFixtures.distilledRows(output);
    final double[][] pooled = {{0.6, 1.2}, {0.75, 0.75}, {1.2, 0.6}};
    for (int term = 0; term < pooled.length; term++) {
      final int row = 4 + term;
      final double weight = SIF / (SIF + 840.0 / (1443.0 * (row + 2)));
      assertEquals(pooled[term][0] * weight, rows[row][2], 1e-9, "term " + term);
      assertEquals(pooled[term][1] * weight, rows[row][3], 1e-9, "term " + term);
    }
    assertEquals(List.of("tea coffee tea", "coffee tea", "coffee coffee tea"),
        Files.readAllLines(output.resolve(ModelFileNames.TERMS)));
  }

  /** A term file left by an earlier distillation cannot describe a matrix without term rows. */
  @Test
  void testRemovesATermFileOfAnEarlierDistillation(@TempDir Path dir) throws IOException {
    final Path output = Files.createDirectories(dir.resolve("output"));
    Files.writeString(output.resolve(ModelFileNames.TERMS), "stale term\n");

    final ModelDistiller.Result result = distiller(256, dir.resolve("scratch")).distill(
        unitTeacher(dir.resolve("teacher"), new LookupTeacherEncoder(UNIT_TABLE)), output);

    assertEquals(0, result.termCount());
    assertFalse(Files.exists(output.resolve(ModelFileNames.TERMS)));
  }

  /**
   * A Unigram teacher's trained SentencePiece file is copied into the model directory, which
   * then loads in the SentencePiece layout; the teacher sees each piece between {@code <s>} and
   * {@code </s>}.
   */
  @Test
  void testCopiesTheSentencePieceFileOfAUnigramTeacher(@TempDir Path dir) throws IOException {
    final Path teacher = dir.resolve("teacher");
    final List<String> vocabulary = DistillationFixtures.writeUnigramTeacher(teacher);
    final LookupTeacherEncoder encoder = new LookupTeacherEncoder(
        DistillationFixtures.gaussianTable(vocabulary.size(), DIMENSION, 11));
    FakeTeacherEncoderProvider.install(teacher, encoder);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(2, dir.resolve("scratch"))
        .distill(teacher, output);

    assertEquals("SentencePiece", result.family());
    assertEquals(vocabulary.size(), result.vocabularySize());
    assertEquals(-1L, Files.mismatch(teacher.resolve(DistillationFixtures.SENTENCEPIECE_FILE),
        output.resolve(DistillationFixtures.SENTENCEPIECE_FILE)));
    assertArrayEquals(new long[][] {{DistillationFixtures.BOS_ID, 0, DistillationFixtures.EOS_ID}},
        encoder.batches().get(0));
    assertEquals(2, StaticEmbeddingModel.load(output).dimension());
  }

  /**
   * A Unigram teacher without its trained SentencePiece file still distills without terms when
   * its {@code tokenizer.json} is self-contained, with the normalizer and pre-tokenizer the
   * Model2Vec Unigram layout reads: the model loads from the written {@code tokenizer.json}.
   */
  @Test
  void testDistillsAUnigramTeacherWithoutItsSentencePieceFile(@TempDir Path dir)
      throws IOException {
    final Path teacher = dir.resolve("teacher");
    final List<String> vocabulary = DistillationFixtures.writeUnigramTeacher(teacher);
    Files.delete(teacher.resolve(DistillationFixtures.SENTENCEPIECE_FILE));
    final Path tokenizerJson = teacher.resolve(ModelFileNames.TOKENIZER_JSON);
    Files.writeString(tokenizerJson, Files.readString(tokenizerJson).replace(
        "{\"version\":\"1.0\",", "{\"version\":\"1.0\","
            + "\"normalizer\":{\"type\":\"Precompiled\",\"precompiled_charsmap\":\"\"},"
            + "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\u2581\","
            + "\"prepend_scheme\":\"always\",\"split\":false},"));
    FakeTeacherEncoderProvider.install(teacher, new LookupTeacherEncoder(
        DistillationFixtures.gaussianTable(vocabulary.size(), DIMENSION, 11)));
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(2, dir.resolve("scratch"))
        .distill(teacher, output);

    assertEquals("Unigram", result.family());
    assertEquals(vocabulary.size(), result.vocabularySize());
    assertFalse(Files.exists(output.resolve(DistillationFixtures.SENTENCEPIECE_FILE)));
    assertEquals(2, StaticEmbeddingModel.load(output).dimension());
  }

  /**
   * A term that the teacher's tokenizer segments into one vocabulary token runs through the
   * teacher as exactly that token's sequence and would duplicate its row, so it is dropped. A
   * SentencePiece token carries the word-start marker, as {@code ▁water} does, so the term
   * {@code water} is such a duplicate although it is not spelled like the token; a phrase of two
   * pieces is kept.
   */
  @Test
  void testDropsATermThatSegmentsToOneSentencePieceToken(@TempDir Path dir) throws IOException {
    final Path teacher = dir.resolve("teacher");
    final List<String> vocabulary = DistillationFixtures.writeUnigramTeacher(teacher);
    final LookupTeacherEncoder encoder = new LookupTeacherEncoder(
        DistillationFixtures.gaussianTable(vocabulary.size(), DIMENSION, 17));
    FakeTeacherEncoderProvider.install(teacher, encoder);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(2, dir.resolve("scratch"))
        .distill(teacher, output, List.of("water", "water fast"));

    assertTrue(vocabulary.contains("\u2581water"));
    assertEquals(1, result.termCount());
    assertEquals(List.of("water fast"), Files.readAllLines(output.resolve(ModelFileNames.TERMS)));
    assertTrue(progress.contains("Dropped 1 terms already present as vocabulary tokens"),
        progress.toString());
  }

  /**
   * A word the teacher does not know segments into the unknown token alone. Model2Vec keeps such
   * a term as a row of its own, and so does the distiller.
   */
  @Test
  void testKeepsATermThatSegmentsToTheUnknownToken(@TempDir Path dir) throws IOException {
    final LookupTeacherEncoder teacher = new LookupTeacherEncoder(UNIT_TABLE);
    final Path output = dir.resolve("output");

    final ModelDistiller.Result result = distiller(256, dir.resolve("scratch")).distill(
        unitTeacher(dir.resolve("teacher"), teacher), output, List.of("zzz"));

    assertEquals(1, result.termCount());
    assertArrayEquals(new long[][] {{2, 1, 3}}, teacher.batches().get(2));
  }

  /**
   * Terms need the teacher's own segmentation, and a Unigram teacher segments through its trained
   * SentencePiece file. Without that file the distillation fails before the teacher encodes
   * anything, not after the whole vocabulary has run through it.
   */
  @Test
  void testRejectsTermsWithoutTheSegmentationFileBeforeEncoding(@TempDir Path dir)
      throws IOException {
    final Path teacher = dir.resolve("teacher");
    final List<String> vocabulary = DistillationFixtures.writeUnigramTeacher(teacher);
    Files.delete(teacher.resolve(DistillationFixtures.SENTENCEPIECE_FILE));
    final LookupTeacherEncoder encoder = new LookupTeacherEncoder(
        DistillationFixtures.gaussianTable(vocabulary.size(), DIMENSION, 13));
    FakeTeacherEncoderProvider.install(teacher, encoder);
    final Path output = dir.resolve("output");
    final ModelDistiller distiller = distiller(2, dir.resolve("scratch"));

    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> distiller.distill(teacher, output, List.of("water")));

    assertEquals("Teacher directory " + teacher + " has no trained SentencePiece file (one of "
        + "sentencepiece.bpe.model, spiece.model, tokenizer.model); distilling terms needs the "
        + "teacher's own segmentation", e.getMessage());
    assertEquals(List.of(), encoder.batchSizes());
    assertFalse(Files.exists(output));
  }

  /**
   * A teacher that fails part way is closed, its exception reaches the caller unchanged, and no
   * output directory is created.
   */
  @Test
  void testClosesATeacherThatFailsAndWritesNothing(@TempDir Path dir) throws IOException {
    final EmbeddingException failure = new EmbeddingException("forward pass failed", null);
    final LookupTeacherEncoder teacher = new LookupTeacherEncoder(UNIT_TABLE) {
      @Override
      public float[][] encodeBatch(long[][] batch) {
        if (!batches().isEmpty()) {
          throw failure;
        }
        return super.encodeBatch(batch);
      }
    };
    final Path output = dir.resolve("output");
    final ModelDistiller distiller = distiller(256, dir.resolve("scratch"));
    final Path teacherDirectory = unitTeacher(dir.resolve("teacher"), teacher);

    assertSame(failure, assertThrows(EmbeddingException.class,
        () -> distiller.distill(teacherDirectory, output)));
    assertEquals(1, teacher.closeCount());
    assertFalse(Files.exists(output));
  }

  /**
   * {@return a lookup teacher over {@link #UNIT_TABLE} that breaks the encoder contract on one
   * call: the vector of the last sequence of that batch, or the whole result, is wrong}
   *
   * @param call The zero-based call that misbehaves: 0 is the first vocabulary row alone, 1 the
   *             other vocabulary rows, 2 the term batch.
   * @param mode How the result is wrong.
   */
  private LookupTeacherEncoder misbehavingTeacher(int call, String mode) {
    return new LookupTeacherEncoder(UNIT_TABLE) {
      @Override
      public float[][] encodeBatch(long[][] batch) {
        final boolean misbehave = batches().size() == call;
        final float[][] pooled = super.encodeBatch(batch);
        if (!misbehave) {
          return pooled;
        }
        final int last = pooled.length - 1;
        switch (mode) {
          case "no result" -> {
            return null;
          }
          case "one vector less" -> {
            return Arrays.copyOf(pooled, last);
          }
          case "a null vector" -> pooled[last] = null;
          case "an empty vector" -> pooled[last] = new float[0];
          case "a longer vector" -> pooled[last] = Arrays.copyOf(pooled[last], DIMENSION + 1);
          case "a shorter vector" -> pooled[last] = Arrays.copyOf(pooled[last], DIMENSION - 1);
          default -> throw new IllegalArgumentException(mode);
        }
        return pooled;
      }
    };
  }

  /**
   * The distiller checks what a teacher encoder returns, whichever provider made it: one vector
   * per sequence, each with the dimension of the first vector. A teacher that breaks this fails
   * the distillation with an {@link EmbeddingException} before any output is written, on the
   * vocabulary batches and on the term batches alike.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "0|no result|The teacher encoder returned no vectors for a batch of 1 sequences",
      "1|no result|The teacher encoder returned no vectors for a batch of 3 sequences",
      "1|one vector less|The teacher encoder returned 2 vectors for a batch of 3 sequences",
      "1|a null vector|The teacher encoder returned no vector for sequence 2 of a batch of 3",
      "0|an empty vector|The teacher encoder returned an empty vector for sequence 0 of a batch "
          + "of 1",
      "1|a longer vector|The teacher encoder returned a vector of dimension 5 for sequence 2 of a "
          + "batch of 3; the first vector had dimension 4",
      "1|a shorter vector|The teacher encoder returned a vector of dimension 3 for sequence 2 of "
          + "a batch of 3; the first vector had dimension 4",
      "2|a longer vector|The teacher encoder returned a vector of dimension 5 for sequence 0 of a "
          + "batch of 1; the first vector had dimension 4",
      "2|one vector less|The teacher encoder returned 0 vectors for a batch of 1 sequences"})
  void testRejectsAnEncoderThatBreaksItsContract(int call, String mode, String message,
                                                @TempDir Path dir) throws IOException {
    final LookupTeacherEncoder teacher = misbehavingTeacher(call, mode);
    final Path teacherDirectory = unitTeacher(dir.resolve("teacher"), teacher);
    final Path output = dir.resolve("output");
    final ModelDistiller distiller = distiller(256, dir.resolve("scratch"));

    final EmbeddingException e = assertThrows(EmbeddingException.class,
        () -> distiller.distill(teacherDirectory, output, List.of("tea coffee")));

    assertEquals(message, e.getMessage());
    assertEquals(1, teacher.closeCount());
    assertFalse(Files.exists(output));
  }

  /**
   * The distilled table is one Java array of rows times the teacher's dimension. A teacher too
   * wide for its vocabulary to fit, here 2048 rows of 2^20 values, is rejected once the first
   * vector shows its dimension, instead of overflowing the array size.
   */
  @Test
  void testRejectsATableLargerThanAJavaArray(@TempDir Path dir) throws IOException {
    final int dimension = 1 << 20;
    final List<String> content = new ArrayList<>();
    for (int i = 0; i < 2046; i++) {
      content.add("token" + i);
    }
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(dir.resolve("teacher"), content);
    final LookupTeacherEncoder encoder = new LookupTeacherEncoder(new float[1][1]) {
      @Override
      public float[][] encodeBatch(long[][] batch) {
        batches().add(batch);
        return new float[batch.length][dimension];
      }
    };
    FakeTeacherEncoderProvider.install(teacher, encoder);
    final Path output = dir.resolve("output");
    final ModelDistiller distiller = distiller(256, dir.resolve("scratch"));

    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> distiller.distill(teacher, output));

    assertEquals("Teacher " + teacher + " gives a table of 2048 rows of dimension 1048576, "
        + "more values than one Java array holds (2147483639)", e.getMessage());
    assertEquals(List.of(1), encoder.batchSizes());
    assertEquals(1, encoder.closeCount());
    assertFalse(Files.exists(output));
  }

  /** A lookup without a provider for the teacher's graph fails before anything is written. */
  @Test
  void testFailsWhenNoProviderSupportsTheTeacher(@TempDir Path dir) throws IOException {
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(dir.resolve("teacher"),
        List.of("coffee"));
    Files.createDirectories(teacher.resolve("onnx"));
    Files.writeString(teacher.resolve(ModelFileNames.ONNX_MODEL), "not installed");
    final Path output = dir.resolve("output");
    final ModelDistiller distiller = new ModelDistiller(256, null,
        Providers.of(TeacherEncoderProvider.class));

    assertThrows(UnsatisfiedProviderException.class,
        () -> distiller.distill(teacher, output));
    assertFalse(Files.exists(output));
  }
}
