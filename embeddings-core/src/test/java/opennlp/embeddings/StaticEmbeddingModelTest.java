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
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.embeddings.StaticEmbeddingModel.Casing;
import opennlp.embeddings.StaticEmbeddingModel.Normalization;
import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StaticEmbeddingModelTest {

  // Fixture vocabulary: [CLS]=0, [SEP]=1, [UNK]=2, hello=3, world=4, cat=5.
  private static final List<String> VOCAB_TOKENS =
      List.of("[CLS]", "[SEP]", "[UNK]", "hello", "world", "cat");
  private static final int DIMENSION = 3;

  // Row i is [i, i*10, i*100], so hand-computed expected pooled vectors are easy to verify.
  private static final float[][] ROWS = {
      {0f, 0f, 0f},       // [CLS]
      {1f, 10f, 100f},    // [SEP]
      {2f, 20f, 200f},    // [UNK]
      {3f, 30f, 300f},    // hello
      {4f, 40f, 400f},    // world
      {5f, 50f, 500f},    // cat
  };

  private Path writeVocab(Path dir) throws IOException {
    final Path file = dir.resolve("vocab.txt");
    Files.write(file, VOCAB_TOKENS);
    return file;
  }

  private Path writeSafetensors(Path dir, boolean withWeights) throws IOException {
    final Path file = dir.resolve("model.safetensors");
    if (withWeights) {
      // Weight per row: [1, 1, 1, 2, 1, 1] so "hello" (row 3) counts double in the sum but not
      // in the pooling denominator, which is the exact behavior being pinned.
      SafetensorsTestFiles.write(file,
          SafetensorsTestFiles.matrix("embeddings", ROWS),
          SafetensorsTestFiles.vector("weights", new float[] {1f, 1f, 1f, 2f, 1f, 1f}));
    } else {
      SafetensorsTestFiles.write(file, SafetensorsTestFiles.matrix("embeddings", ROWS));
    }
    return file;
  }

  private Path writeSafetensorsF16(Path dir) throws IOException {
    final Path file = dir.resolve("model.safetensors");
    SafetensorsTestFiles.write(file, "F16", SafetensorsTestFiles.matrix("embeddings", ROWS));
    return file;
  }

  @Test
  void testEmbedMeanPoolsWithoutWeights(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    final float[] result = model.embed("hello world");

    // (hello + world) / 2 = ([3,30,300] + [4,40,400]) / 2 = [3.5, 35, 350]
    assertArrayEquals(new float[] {3.5f, 35f, 350f}, result, 1e-5f);
  }

  @Test
  void testLoadsAnF16EmbeddingMatrix(@TempDir Path dir) throws IOException {
    // model2vec writes float16 by default, so the loader must accept it and widen to float.
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensorsF16(dir),
            Casing.UNCASED, Normalization.NONE);

    assertEquals(DIMENSION, model.dimension());
    // (hello + world) / 2 = [3.5, 35, 350]; the row values are all exact in IEEE half.
    assertArrayEquals(new float[] {3.5f, 35f, 350f}, model.embed("hello world"), 1e-2f);
  }

  @Test
  void testLoadsAModelWhoseVocabularyDroppedTheFrameTokens(@TempDir Path dir) throws IOException {
    // Model2Vec mean-pools content pieces and never frames, so it removes [CLS]/[SEP] from the
    // distilled table, keeping only [PAD]/[UNK]. Such a table must still load; the loader caches
    // the frame onto the unknown row and pooling skips it. The content rows below carry the same
    // values as the framed fixture, so the embedding must match it piece for piece.
    final List<String> tokens = List.of("[PAD]", "[UNK]", "hello", "world", "cat");
    final float[][] rows = {
        {9f, 9f, 9f},       // [PAD], never pooled
        {8f, 8f, 8f},       // [UNK], never pooled
        {3f, 30f, 300f},    // hello, same as the framed fixture's row
        {4f, 40f, 400f},    // world, same as the framed fixture's row
        {5f, 50f, 500f},    // cat, same as the framed fixture's row
    };
    final Path vocab = dir.resolve("vocab.txt");
    Files.write(vocab, tokens);
    final Path tensors = dir.resolve("model.safetensors");
    SafetensorsTestFiles.write(tensors, SafetensorsTestFiles.matrix("embeddings", rows));

    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(vocab, tensors, Casing.UNCASED, Normalization.NONE);

    // (hello + world) / 2, identical to testEmbedMeanPoolsWithoutWeights: the cached frame and
    // any [UNK] are skipped, so only the two content pieces pool.
    assertArrayEquals(new float[] {3.5f, 35f, 350f}, model.embed("hello world"), 1e-5f);
    // "xyzzy" folds to [UNK] and is dropped, leaving just "cat".
    assertArrayEquals(new float[] {5f, 50f, 500f}, model.embed("cat xyzzy"), 1e-5f);
    // Text with no content pieces is a zero vector, not the frame or [UNK] vector.
    assertArrayEquals(new float[] {0f, 0f, 0f}, model.embed("xyzzy"), 1e-5f);
    // The unknown row must never surface as a neighbor.
    for (final Neighbor neighbor : model.mostSimilar("cat", 4)) {
      assertTrue(!"[UNK]".equals(neighbor.token()) && !"[PAD]".equals(neighbor.token()),
          "a special row leaked into neighbors: " + neighbor.token());
    }
  }

  @Test
  void testRejectsAWordPieceVocabularyWithoutUnknownToken(@TempDir Path dir) throws IOException {
    final List<String> tokens = List.of("[CLS]", "[SEP]", "hello", "world");
    final float[][] rows = {{0f, 0f, 0f}, {1f, 1f, 1f}, {2f, 2f, 2f}, {3f, 3f, 3f}};
    final Path vocab = dir.resolve("vocab.txt");
    Files.write(vocab, tokens);
    final Path tensors = dir.resolve("model.safetensors");
    SafetensorsTestFiles.write(tensors, SafetensorsTestFiles.matrix("embeddings", rows));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(vocab, tensors, Casing.UNCASED, Normalization.NONE));
    assertEquals("Vocabulary " + vocab + " has no [UNK] token; a WordPiece embedding model needs "
        + "an unknown token as the fallback for out-of-vocabulary text", e.getMessage());
  }

  @Test
  void testEmbedAppliesPerTokenWeightsButDividesByTokenCount(@TempDir Path dir)
      throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, true),
            Casing.UNCASED, Normalization.NONE);

    final float[] result = model.embed("hello world");

    // hello has weight 2: (2*[3,30,300] + 1*[4,40,400]) / 2 (denominator is token COUNT, not
    // the sum of weights) = ([6,60,600] + [4,40,400]) / 2 = [5, 50, 500]
    assertArrayEquals(new float[] {5f, 50f, 500f}, result, 1e-5f);
  }

  @Test
  void testMeanPoolingDoesNotOverflowFiniteRows(@TempDir Path dir) throws IOException {
    final Path vocabulary = dir.resolve("large-vocab.txt");
    Files.write(vocabulary, List.of("[CLS]", "[SEP]", "[UNK]", "large", "value"));
    final Path tensors = dir.resolve("large-model.safetensors");
    SafetensorsTestFiles.write(tensors, SafetensorsTestFiles.matrix("embeddings", new float[][] {
        {0f}, {0f}, {0f}, {Float.MAX_VALUE}, {Float.MAX_VALUE}
    }));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(vocabulary, tensors,
        Casing.UNCASED, Normalization.NONE);

    final float[] result = model.embed("large value");

    assertArrayEquals(new float[] {Float.MAX_VALUE}, result);
  }

  @Test
  void testL2NormalizationHandlesFiniteVectorsWhoseNormExceedsFloatRange(@TempDir Path dir)
      throws IOException {
    final Path vocabulary = dir.resolve("large-vocab.txt");
    Files.write(vocabulary, List.of("[CLS]", "[SEP]", "[UNK]", "large"));
    final Path tensors = dir.resolve("large-model.safetensors");
    SafetensorsTestFiles.write(tensors, SafetensorsTestFiles.matrix("embeddings", new float[][] {
        {0f, 0f}, {0f, 0f}, {0f, 0f}, {Float.MAX_VALUE, Float.MAX_VALUE}
    }));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(vocabulary, tensors,
        Casing.UNCASED, Normalization.L2);

    final float[] result = model.embed("large");

    final float normalizedCoordinate = (float) (1.0 / Math.sqrt(2.0));
    assertArrayEquals(new float[] {normalizedCoordinate, normalizedCoordinate}, result, 1e-6f);
  }

  @Test
  void testFinitePoolingWeightsDoNotProduceInfiniteCoordinates(@TempDir Path dir)
      throws IOException {
    final Path vocabulary = dir.resolve("weighted-vocab.txt");
    Files.write(vocabulary, List.of("[CLS]", "[SEP]", "[UNK]", "large"));
    final Path tensors = dir.resolve("weighted-model.safetensors");
    SafetensorsTestFiles.write(tensors,
        SafetensorsTestFiles.matrix("embeddings", new float[][] {
            {0f}, {0f}, {0f}, {Float.MAX_VALUE}
        }),
        SafetensorsTestFiles.vector("weights", new float[] {1f, 1f, 1f, Float.MAX_VALUE}));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(vocabulary, tensors,
        Casing.UNCASED, Normalization.NONE);

    final float[] result = model.embed("large");

    assertArrayEquals(new float[] {Float.MAX_VALUE}, result);
  }

  @Test
  void testL2NormalizationPrecedesFloatNarrowing(@TempDir Path dir) throws IOException {
    final Path vocabulary = dir.resolve("weighted-vocab.txt");
    Files.write(vocabulary, List.of("[CLS]", "[SEP]", "[UNK]", "large"));
    final Path tensors = dir.resolve("weighted-model.safetensors");
    SafetensorsTestFiles.write(tensors,
        SafetensorsTestFiles.matrix("embeddings", new float[][] {
            {0f, 0f}, {0f, 0f}, {0f, 0f}, {Float.MAX_VALUE, 1f}
        }),
        SafetensorsTestFiles.vector("weights", new float[] {1f, 1f, 1f, Float.MAX_VALUE}));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(vocabulary, tensors,
        Casing.UNCASED, Normalization.L2);

    final float[] result = model.embed("large");

    assertEquals(1f, result[0]);
    assertEquals((float) (1.0 / Float.MAX_VALUE), result[1], Float.MIN_VALUE);
  }

  @Test
  void testL2NormalizationGivesATinyVectorUnitLength(@TempDir Path dir) throws IOException {
    final Path vocabulary = dir.resolve("tiny-vocab.txt");
    Files.write(vocabulary, List.of("[CLS]", "[SEP]", "[UNK]", "tiny"));
    final Path tensors = dir.resolve("tiny-model.safetensors");
    SafetensorsTestFiles.write(tensors, SafetensorsTestFiles.matrix("embeddings", new float[][] {
        {0f, 0f}, {0f, 0f}, {0f, 0f}, {3e-14f, 4e-14f}
    }));
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(vocabulary, tensors,
        Casing.UNCASED, Normalization.L2);

    // The row has the length 5e-14 and a direction; normalizing keeps the direction.
    assertArrayEquals(new float[] {0.6f, 0.8f}, model.embed("tiny"), 1e-6f);
  }

  @Test
  void testEmbedNormalizesToUnitLength(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.L2);

    final float[] result = model.embed("cat");

    double normSquared = 0;
    for (final float v : result) {
      normSquared += (double) v * v;
    }
    assertEquals(1.0, Math.sqrt(normSquared), 1e-5);
    // Direction preserved: cat's raw vector is [5, 50, 500], i.e. a positive multiple of
    // [1, 10, 100]; the normalized result must be that same direction.
    assertTrue(result[1] / result[0] > 9.9f && result[1] / result[0] < 10.1f);
  }

  @Test
  void testEmbedSkipsUnknownTokens(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    // "xyzzy" cannot be represented by any vocabulary piece, so it becomes [UNK] and must be
    // excluded from both the sum and the pooling denominator, leaving just "cat".
    final float[] result = model.embed("cat xyzzy");

    assertArrayEquals(new float[] {5f, 50f, 500f}, result, 1e-5f);
  }

  @Test
  void testEmbedOfTextWithNoInVocabularyTokensIsZeroVector(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    assertArrayEquals(new float[] {0f, 0f, 0f}, model.embed("xyzzy"), 1e-5f);
  }

  @Test
  void testEmbedOfEmptyTextIsZeroVectorNotAnError(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.L2);

    assertArrayEquals(new float[] {0f, 0f, 0f}, model.embed(""), 1e-5f);
  }

  @Test
  void testEmbedOfWhitespaceOnlyTextIsZeroVector(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    // Whitespace-only text produces no content pieces at all, unlike unknown text, which still
    // produces a (skipped) [UNK]; both must pool to the zero vector without dividing by zero.
    assertArrayEquals(new float[] {0f, 0f, 0f}, model.embed(" \t\n "), 1e-5f);
  }

  @Test
  void testEmbedSkipsSupplementaryPlaneTextAsUnknown(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    // An emoji is a supplementary-plane character (a surrogate pair in Java) no vocabulary
    // piece covers; it must fold to [UNK] and be skipped, leaving just "cat" in the pool.
    assertArrayEquals(new float[] {5f, 50f, 500f}, model.embed("cat \uD83D\uDE00"), 1e-5f);
  }

  @Test
  void testDimensionAndVocabularySizeAccessors(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    assertEquals(DIMENSION, model.dimension());
    assertEquals(VOCAB_TOKENS.size(), model.vocabularySize());
  }

  @Test
  void testEmbedRejectsNullText(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    assertEquals("text must not be null",
        assertThrows(IllegalArgumentException.class, () -> model.embed(null)).getMessage());
  }

  @Test
  void testLoadRejectsNullArguments(@TempDir Path dir) throws IOException {
    final Path vocab = writeVocab(dir);
    final Path tensors = writeSafetensors(dir, false);

    assertEquals("vocabularyFile must not be null", assertThrows(IllegalArgumentException.class,
        () -> StaticEmbeddingModel.load(null, tensors, Casing.UNCASED, Normalization.NONE))
        .getMessage());
    assertEquals("safetensorsFile must not be null", assertThrows(IllegalArgumentException.class,
        () -> StaticEmbeddingModel.load(vocab, null, Casing.UNCASED, Normalization.NONE))
        .getMessage());
    assertEquals("casing must not be null", assertThrows(IllegalArgumentException.class,
        () -> StaticEmbeddingModel.load(vocab, tensors, null, Normalization.NONE))
        .getMessage());
    assertEquals("normalization must not be null", assertThrows(IllegalArgumentException.class,
        () -> StaticEmbeddingModel.load(vocab, tensors, Casing.UNCASED, null))
        .getMessage());
  }

  @Test
  void testLoadRejectsAMissingVocabularyFile(@TempDir Path dir) throws IOException {
    final Path tensors = writeSafetensors(dir, false);
    final Path absent = dir.resolve("absent.txt");

    assertEquals("File does not exist or is not a regular file: " + absent,
        assertThrows(IllegalArgumentException.class, () -> StaticEmbeddingModel.load(absent,
            tensors, Casing.UNCASED, Normalization.NONE)).getMessage());
  }

  @Test
  void testLoadRejectsVocabularySizeMismatch(@TempDir Path dir) throws IOException {
    final Path shortVocab = dir.resolve("short-vocab.txt");
    Files.write(shortVocab, List.of("[CLS]", "[SEP]", "[UNK]"));

    // Malformed model content (files that disagree) is a checked InvalidFormatException, not
    // an IllegalArgumentException; the latter is reserved for caller argument errors.
    final Path tensors = writeSafetensors(dir, false);
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(shortVocab, tensors, Casing.UNCASED, Normalization.NONE));
    assertEquals("Vocabulary " + shortVocab + " has 3 tokens but embedding matrix 'embeddings' in "
        + tensors + " has 6 rows; these files do not belong to the same model", e.getMessage());
  }

  @Test
  void testLoadRejectsAZeroDimensionMatrix(@TempDir Path dir) throws IOException {
    final float[][] rows = new float[VOCAB_TOKENS.size()][0];
    final Path tensors = dir.resolve("zero-dimension.safetensors");
    SafetensorsTestFiles.write(tensors,
        SafetensorsTestFiles.matrix("embeddings", rows));

    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(writeVocab(dir), tensors,
            Casing.UNCASED, Normalization.NONE));

    assertEquals("Embedding matrix 'embeddings' in " + tensors + " has dimension 0",
        error.getMessage());
  }

  /**
   * The distiller replaces non-finite teacher values with zero before writing, so a non-finite
   * value in a loaded matrix marks a corrupt or foreign file. It would defeat both the zero-norm
   * guard and every similarity comparison downstream, so loading rejects it.
   */
  @ParameterizedTest
  @ValueSource(floats = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
  void testLoadRejectsANonFiniteMatrixValue(float value, @TempDir Path dir) throws IOException {
    final float[][] rows = new float[ROWS.length][];
    for (int r = 0; r < ROWS.length; r++) {
      rows[r] = ROWS[r].clone();
    }
    rows[4][1] = value;
    final Path vocab = writeVocab(dir);
    final Path tensors = dir.resolve("non-finite.safetensors");
    SafetensorsTestFiles.write(tensors, SafetensorsTestFiles.matrix("embeddings", rows));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(vocab, tensors, Casing.UNCASED, Normalization.NONE));
    assertEquals("Embedding matrix 'embeddings' in " + tensors + " holds the non-finite value "
        + value + " in row 4; the matrix is corrupt", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(floats = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY})
  void testLoadRejectsANonFiniteWeight(float value, @TempDir Path dir) throws IOException {
    final Path vocab = writeVocab(dir);
    final Path tensors = dir.resolve("non-finite-weight.safetensors");
    SafetensorsTestFiles.write(tensors,
        SafetensorsTestFiles.matrix("embeddings", ROWS),
        SafetensorsTestFiles.vector("weights", new float[] {1f, 1f, 1f, 1f, value, 1f}));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(vocab, tensors, Casing.UNCASED, Normalization.NONE));
    assertEquals("Tensor 'weights' in " + tensors + " holds the non-finite value " + value
        + " in row 4; the tensor is corrupt", e.getMessage());
  }

  @Test
  void testLoadRejectsWeightsSizeMismatch(@TempDir Path dir) throws IOException {
    // A weights tensor sized for a different (smaller) vocabulary than the embedding matrix.
    final Path file = dir.resolve("mismatched.safetensors");
    SafetensorsTestFiles.write(file,
        SafetensorsTestFiles.matrix("embeddings", ROWS),
        SafetensorsTestFiles.vector("weights", new float[] {1f}));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(writeVocab(dir), file, Casing.UNCASED, Normalization.NONE));
    assertEquals("Tensor 'weights' in " + file + " has 1 elements but the model has 6 rows",
        e.getMessage());
  }

  @Test
  void testLoadRejectsWeightsThatAreNotOneDimensional(@TempDir Path dir) throws IOException {
    final Path vocabulary = dir.resolve("scalar-weight-vocab.txt");
    Files.write(vocabulary, List.of("[UNK]"));
    final Path tensors = dir.resolve("scalar-weight.safetensors");
    SafetensorsTestFiles.write(tensors,
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{1f}}),
        new SafetensorsTestFiles.Tensor("weights", new int[0], new float[] {1f}));

    final InvalidFormatException exception = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(vocabulary, tensors,
            Casing.UNCASED, Normalization.NONE));

    assertEquals("Tensor 'weights' in " + tensors + " must be 1-D, but its shape is []",
        exception.getMessage());
  }

  // Writes the two JSON configuration files of a published model directory alongside the
  // vocab/safetensors fixtures, with the shapes real releases use (extra fields, floats,
  // nested objects, an explicit strip_accents null).
  private void writeConfigs(Path dir, String normalize, String doLowerCase)
      throws IOException {
    Files.writeString(dir.resolve("config.json"),
        "{\"model_type\":\"model2vec\",\"architectures\":[\"StaticModel\"],"
            + "\"apply_pca\":256,\"normalize\":" + normalize + ",\"hidden_dim\":3}");
    Files.writeString(dir.resolve("tokenizer_config.json"),
        "{\"added_tokens_decoder\":{\"0\":{\"content\":\"[PAD]\",\"special\":true}},"
            + "\"do_lower_case\":" + doLowerCase + ",\"strip_accents\":null,"
            + "\"tokenizer_class\":\"BertTokenizer\"}");
  }

  @Test
  void testLoadsFromAModelDirectory(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "true");

    final StaticEmbeddingModel model = StaticEmbeddingModel.load(dir);

    // Same fixture and switches as testEmbedMeanPoolsWithoutWeights, resolved from the configs
    // this time; the upper-cased input additionally proves do_lower_case was picked up.
    assertArrayEquals(new float[] {3.5f, 35f, 350f}, model.embed("HELLO WORLD"), 1e-5f);
  }

  @Test
  void testDirectoryLoadReadsCasedFromTheTokenizerConfig(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "false");

    final StaticEmbeddingModel model = StaticEmbeddingModel.load(dir);

    // do_lower_case=false maps to Casing.CASED: lower-case text still matches the vocabulary...
    assertArrayEquals(new float[] {3.5f, 35f, 350f}, model.embed("hello world"), 1e-5f);
    // ...but upper-case text is preserved as-is, matches no cased vocabulary entry, folds to
    // the (skipped) [UNK], and pools to the zero vector instead of being lower-cased first.
    assertArrayEquals(new float[] {0f, 0f, 0f}, model.embed("HELLO WORLD"), 1e-5f);
  }

  @Test
  void testDirectoryLoadReadsNormalizeFromTheConfig(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "true", "true");

    final float[] result = StaticEmbeddingModel.load(dir).embed("cat");

    double normSquared = 0;
    for (final float v : result) {
      normSquared += (double) v * v;
    }
    assertEquals(1.0, Math.sqrt(normSquared), 1e-5);
  }

  @Test
  void testDirectoryLoadRejectsNullAndNonDirectory(@TempDir Path dir) throws IOException {
    assertEquals("modelDirectory must not be null",
        assertThrows(IllegalArgumentException.class, () -> StaticEmbeddingModel.load(null))
            .getMessage());
    final Path absent = dir.resolve("absent");
    assertEquals("Model directory does not exist or is not a directory: " + absent,
        assertThrows(IllegalArgumentException.class, () -> StaticEmbeddingModel.load(absent))
            .getMessage());
    final Path file = writeVocab(dir);
    assertEquals("Model directory does not exist or is not a directory: " + file,
        assertThrows(IllegalArgumentException.class, () -> StaticEmbeddingModel.load(file))
            .getMessage());
  }

  @Test
  void testDirectoryLoadRejectsADirectoryWithoutEitherLayout(@TempDir Path dir) {
    assertEquals("Model directory " + dir + " has neither a vocab.txt (WordPiece layout) nor a "
            + "tokenizer.json (Unigram layout)",
        assertThrows(InvalidFormatException.class, () -> StaticEmbeddingModel.load(dir))
            .getMessage());
  }

  @Test
  void testDirectoryLoadRejectsATokenizerConfigWithoutDoLowerCase(@TempDir Path dir)
      throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "true");
    Files.writeString(dir.resolve("tokenizer_config.json"), "{\"strip_accents\":null}");

    assertEquals(dir.resolve("tokenizer_config.json") + " has no boolean 'do_lower_case' "
            + "field; use load(vocabularyFile, safetensorsFile, casing, normalization) and choose "
            + "explicitly",
        assertThrows(InvalidFormatException.class, () -> StaticEmbeddingModel.load(dir))
            .getMessage());
  }

  @Test
  void testDirectoryLoadNamesTheMissingFile(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    // no config.json, no tokenizer_config.json

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> StaticEmbeddingModel.load(dir));
    assertEquals("Model directory " + dir + " has no tokenizer_config.json; for a different "
        + "layout, use the explicit load overloads", e.getMessage());
  }

  @Test
  void testDirectoryLoadRejectsAConfigWithoutNormalize(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "true");
    Files.writeString(dir.resolve("config.json"), "{\"model_type\":\"model2vec\"}");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> StaticEmbeddingModel.load(dir));
    assertEquals(dir.resolve("config.json") + " has no boolean 'normalize' field; use the "
        + "explicit load overloads and specify the normalization", e.getMessage());
  }

  @Test
  void testDirectoryLoadRejectsAConfigDeclaringNonMeanPooling(@TempDir Path dir)
      throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "true");
    // Only mean pooling is implemented, so a config declaring another operation is invalid.
    Files.writeString(dir.resolve("config.json"),
        "{\"model_type\":\"model2vec\",\"normalize\":false,\"pooling\":\"max\"}");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> StaticEmbeddingModel.load(dir));
    assertEquals(dir.resolve("config.json") + " declares pooling 'max' but only 'mean' pooling "
        + "is implemented", e.getMessage());
  }

  @Test
  void testDirectoryLoadAcceptsTheDeclaredMeanPooling(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "true");
    // The pooling the distiller writes; declaring it explicitly must load like omitting it.
    Files.writeString(dir.resolve("config.json"),
        "{\"model_type\":\"model2vec\",\"normalize\":false,\"pooling\":\"mean\"}");

    assertArrayEquals(new float[] {3.5f, 35f, 350f},
        StaticEmbeddingModel.load(dir).embed("hello world"), 1e-5f);
  }

  @Test
  void testDirectoryLoadRejectsContradictoryStripAccents(@TempDir Path dir) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    writeConfigs(dir, "false", "true");
    Files.writeString(dir.resolve("tokenizer_config.json"),
        "{\"do_lower_case\":true,\"strip_accents\":false}");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> StaticEmbeddingModel.load(dir));
    assertEquals(dir.resolve("tokenizer_config.json") + " sets strip_accents=false against "
        + "do_lower_case=true; the single lower-case switch strips accents exactly when "
        + "lower-casing, so this model must be loaded with load(vocabularyFile, "
        + "safetensorsFile, casing, normalization) after making that choice explicitly",
        e.getMessage());
  }

  @Test
  void testTextEmbedderInterfaceMatchesDirectUseAndBatches(@TempDir Path dir) throws IOException {
    final TextEmbedder embedder =
        StaticEmbeddingModel.load(writeVocab(dir), writeSafetensors(dir, false),
            Casing.UNCASED, Normalization.NONE);

    // The CharSequence entry point produces the same vector as the String one, including for a
    // CharSequence that is not a String.
    assertArrayEquals(new float[] {3.5f, 35f, 350f},
        embedder.embed(new StringBuilder("hello world")), 1e-5f);
    assertEquals(DIMENSION, embedder.dimension());

    // The interface's default batch method returns one vector per input, in input order.
    final float[][] vectors = embedder.embedAll(List.of("hello world", "cat"));
    assertEquals(2, vectors.length);
    assertArrayEquals(new float[] {3.5f, 35f, 350f}, vectors[0], 1e-5f);
    assertArrayEquals(new float[] {5f, 50f, 500f}, vectors[1], 1e-5f);

    assertEquals("text must not be null",
        assertThrows(IllegalArgumentException.class, () -> embedder.embed(null)).getMessage());
    assertThrows(IllegalArgumentException.class, () -> embedder.embedAll(null));
  }

  @Test
  void testEachTextOfABatchGetsTheVectorItGetsAlone(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = loadWithMaxLength(dir, "4");
    final List<String> texts =
        List.of("", "cat", "hello world", "xyzzy", "cat ".repeat(50) + "hello");

    final float[][] batch = model.embedAll(texts);

    // An empty text and a long one change nothing for the other texts of the batch.
    for (int i = 0; i < texts.size(); i++) {
      assertArrayEquals(model.embed(texts.get(i)), batch[i], texts.get(i));
    }
    assertArrayEquals(new float[] {0f, 0f, 0f}, batch[0]);
    assertArrayEquals(new float[] {5f, 50f, 500f}, batch[4]);
  }

  // Model2Vec's vocabulary quantization keeps fewer matrix rows than tokens and stores a
  // "mapping" tensor that points every token id at its row.
  private Path writeMappedSafetensors(Path dir, long... mapping) throws IOException {
    final Path file = dir.resolve("mapped.safetensors");
    SafetensorsTestFiles.writeWithMapping(file,
        new float[][] {{1f, 0f, 0f}, {0f, 1f, 0f}}, mapping);
    return file;
  }

  @Test
  void testLoadsAQuantizedTableThroughItsTokenMapping(@TempDir Path dir) throws IOException {
    // hello and cat share row 1, world uses row 0.
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(writeVocab(dir),
        writeMappedSafetensors(dir, 0, 0, 0, 1, 0, 1), Casing.UNCASED, Normalization.NONE);

    assertEquals(DIMENSION, model.dimension());
    assertEquals(VOCAB_TOKENS.size(), model.vocabularySize());
    assertArrayEquals(new float[] {0.5f, 0.5f, 0f}, model.embed("hello world"), 1e-6f);
    assertArrayEquals(new float[] {0f, 1f, 0f}, model.embed("cat"), 1e-6f);
  }

  @Test
  void testTokensThatShareAMappedRowAreEqualNeighbors(@TempDir Path dir) throws IOException {
    // hello and cat share row 1, world uses row 0; the special rows never appear.
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(writeVocab(dir),
        writeMappedSafetensors(dir, 0, 0, 0, 1, 0, 1), Casing.UNCASED, Normalization.NONE);

    assertEquals(List.of(new Neighbor("hello", 1.0), new Neighbor("cat", 1.0),
        new Neighbor("world", 0.0)), model.mostSimilar("cat", 3));
  }

  @Test
  void testAMappedTableWeighsEachTokenByItsOwnWeight(@TempDir Path dir) throws IOException {
    // hello and cat share row 1 but carry the weights 2 and 3.
    final Path file = dir.resolve("mapped-weighted.safetensors");
    SafetensorsTestFiles.writeWithMapping(file, new float[][] {{1f, 0f, 0f}, {0f, 1f, 0f}},
        new float[] {1f, 1f, 1f, 2f, 1f, 3f}, new long[] {0, 0, 0, 1, 0, 1});
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(writeVocab(dir), file,
        Casing.UNCASED, Normalization.NONE);

    // (2 * [0,1,0] + 3 * [0,1,0]) / 2
    assertArrayEquals(new float[] {0f, 2.5f, 0f}, model.embed("hello cat"), 1e-6f);
  }

  @Test
  void testLoadRejectsAMappingThatPointsOutsideTheTable(@TempDir Path dir) throws IOException {
    final Path file = writeMappedSafetensors(dir, 0, 0, 0, 1, 0, 2);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(writeVocab(dir), file, Casing.UNCASED,
            Normalization.NONE));
    assertEquals("Tensor 'mapping' in " + file + " points token 5 at row 2, but embedding "
        + "matrix 'embeddings' has 2 rows", e.getMessage());
  }

  @Test
  void testLoadRejectsAMappingOfTheWrongLength(@TempDir Path dir) throws IOException {
    final Path file = writeMappedSafetensors(dir, 0, 1, 0);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> StaticEmbeddingModel.load(writeVocab(dir), file, Casing.UNCASED,
            Normalization.NONE));
    assertEquals("Tensor 'mapping' in " + file + " has 3 elements but the model has 6 rows",
        e.getMessage());
  }

  // Model2Vec reads max_length from config.json (512 when absent, no limit when null), cuts
  // the text to max_length times the median vocabulary token length in code points before
  // tokenizing, and keeps the first max_length tokens, unknown tokens included, before it
  // drops the unknown ones. Every fixture token is 5 code points long except "cat", so the
  // median is 5.
  private StaticEmbeddingModel loadWithMaxLength(Path dir, String maxLength) throws IOException {
    writeVocab(dir);
    writeSafetensors(dir, false);
    final String field = maxLength == null ? "" : ",\"max_length\":" + maxLength;
    Files.writeString(dir.resolve("config.json"),
        "{\"model_type\":\"model2vec\",\"normalize\":false" + field + "}");
    Files.writeString(dir.resolve("tokenizer_config.json"), "{\"do_lower_case\":true}");
    return StaticEmbeddingModel.load(dir);
  }

  @Test
  void testKeepsTheFirstMaxLengthTokens(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = loadWithMaxLength(dir, "3");

    assertEquals(3, model.maxTokens());
    // "cat cat cat hello" is cut to its first 15 code points, "cat cat cat hel", whose four
    // tokens are cut to the three cats.
    assertArrayEquals(new float[] {5f, 50f, 500f}, model.embed("cat cat cat hello"), 1e-5f);
  }

  @Test
  void testUnknownTokensCountTowardTheMaxLength(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = loadWithMaxLength(dir, "2");

    // [UNK] and cat fill the two places; hello is cut, and the unknown token is not pooled.
    assertArrayEquals(new float[] {5f, 50f, 500f}, model.embed("xyz cat hello"), 1e-5f);
  }

  @Test
  void testMaxLengthDefaultsTo512(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = loadWithMaxLength(dir, null);

    assertEquals(512, model.maxTokens());
    assertArrayEquals(new float[] {5f, 50f, 500f},
        model.embed("cat ".repeat(600) + "hello"), 1e-5f);
  }

  @Test
  void testNullMaxLengthKeepsEveryToken(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = loadWithMaxLength(dir, "null");

    assertEquals(Integer.MAX_VALUE, model.maxTokens());
    // 600 cats and one hello: (600 * 5 + 3) / 601 in the first coordinate.
    final float first = (600f * 5f + 3f) / 601f;
    assertArrayEquals(new float[] {first, first * 10f, first * 100f},
        model.embed("cat ".repeat(600) + "hello"), 1e-3f);
  }

  @Test
  void testWithMaxTokensSetsTheLimitOfAnExplicitlyLoadedModel(@TempDir Path dir)
      throws IOException {
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(writeVocab(dir),
        writeSafetensors(dir, false), Casing.UNCASED, Normalization.NONE);

    final StaticEmbeddingModel limited = model.withMaxTokens(3);

    assertEquals(512, model.maxTokens());
    assertEquals(3, limited.maxTokens());
    // As with max_length 3: the three cats are pooled and hello is cut.
    assertArrayEquals(new float[] {5f, 50f, 500f}, limited.embed("cat cat cat hello"), 1e-5f);
    // The model it came from keeps its own limit and pools all four tokens.
    assertArrayEquals(new float[] {4.5f, 45f, 450f}, model.embed("cat cat cat hello"), 1e-5f);
  }

  @Test
  void testWithMaxTokensOverridesTheConfiguredLimit(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = loadWithMaxLength(dir, "2").withMaxTokens(Integer.MAX_VALUE);

    assertEquals(Integer.MAX_VALUE, model.maxTokens());
    final float first = (600f * 5f + 3f) / 601f;
    assertArrayEquals(new float[] {first, first * 10f, first * 100f},
        model.embed("cat ".repeat(600) + "hello"), 1e-3f);
  }

  @ParameterizedTest
  @ValueSource(ints = {0, -1, Integer.MIN_VALUE})
  void testWithMaxTokensRejectsALimitThatIsNotPositive(int maxTokens, @TempDir Path dir)
      throws IOException {
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(writeVocab(dir),
        writeSafetensors(dir, false), Casing.UNCASED, Normalization.NONE);

    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> model.withMaxTokens(maxTokens));
    assertEquals("maxTokens must be positive", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"0", "-1", "2.5", "\"512\"", "true"})
  void testRejectsAMaxLengthThatIsNotAPositiveInteger(String maxLength, @TempDir Path dir) {
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> loadWithMaxLength(dir, maxLength));
    assertEquals("Field 'max_length' in config.json must be a positive integer or null",
        e.getMessage());
  }
}
