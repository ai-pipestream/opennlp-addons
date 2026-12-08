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

package opennlp.tools.coref.dl;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import ai.onnxruntime.OrtException;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.function.Executable;

import opennlp.dl.InferenceOptions;
import opennlp.dl.Tokens;

public class TokenVectorsDLTest {

  /** Names a directory with {@code model.onnx} and {@code vocab.txt} to run the encoder. */
  private static final String ENCODER_DIR_PROPERTY = "opennlp.dl.encoder.dir";

  private static final Map<String, Integer> VOCAB = Map.of("[CLS]", 0, "[SEP]", 1, "[UNK]", 2,
      "the", 3, "play", 4, "##ing", 5, "##s", 6, ".", 7);

  /** The ids the tiny vocabulary gives the classification and separator tokens. */
  private static final long CLS = 0;
  private static final long SEP = 1;

  /** An encoder over the tiny vocabulary with no session. */
  private TokenVectorsDL tokenizerOnly() {
    return new TokenVectorsDL(null, null, VOCAB, true);
  }

  /**
   * An encoder over the tiny vocabulary whose stand-in model returns, for every input
   * position, a vector of {@code dimension} copies of that position's piece id. Each
   * word vector is then the mean of its piece ids, which shows which pieces were
   * averaged. Every window the model receives is added to {@code windows}, and the inputs
   * the options select are added to {@code inputs}.
   */
  private static TokenVectorsDL pieceIdEncoder(InferenceOptions options, int dimension,
      List<Tokens> windows, List<String> inputs) {
    return new TokenVectorsDL(null, null, VOCAB, true, options, dimension) {
      @Override
      Object infer(Tokens window, InferenceSettings settings) {
        windows.add(window);
        inputs.add("mask=" + settings.includeAttentionMask()
            + " types=" + settings.includeTokenTypeIds());
        final float[][] hidden = new float[window.ids().length][dimension];
        for (int p = 0; p < hidden.length; p++) {
          Arrays.fill(hidden[p], window.ids()[p]);
        }
        return new float[][][] {hidden};
      }
    };
  }

  private static TokenVectorsDL pieceIdEncoder(List<Tokens> windows) {
    return pieceIdEncoder(new InferenceOptions(), 1, windows, new ArrayList<>());
  }

  @Test
  void testWordPiecesExcludeSpecialTokensAndFollowTheVocabulary() {
    final TokenVectorsDL encoder = tokenizerOnly();
    Assertions.assertArrayEquals(new long[] {3}, encoder.pieceIds("The"));
    Assertions.assertArrayEquals(new long[] {4, 5}, encoder.pieceIds("playing"));
    Assertions.assertArrayEquals(new long[] {4, 6, 7}, encoder.pieceIds("plays."));
    Assertions.assertArrayEquals(new long[] {2}, encoder.pieceIds("zebra"));
    Assertions.assertEquals(0, encoder.pieceIds("").length);
  }

  @Test
  void testWordPiecesWithRobertaSpecialTokens() {
    final Map<String, Integer> vocab = Map.of("<s>", 8, "</s>", 9, "<unk>", 10,
        "the", 3, "play", 4, "##ing", 5);
    final TokenVectorsDL encoder = new TokenVectorsDL(null, null, vocab, true);

    Assertions.assertArrayEquals(new long[] {3}, encoder.pieceIds("The"));
    Assertions.assertArrayEquals(new long[] {4, 5}, encoder.pieceIds("playing"));
    Assertions.assertArrayEquals(new long[] {10}, encoder.pieceIds("zebra"));
    Assertions.assertEquals(0, encoder.pieceIds("").length);
  }

  @Test
  void testWindowsPackWordsUpToTheLimitAndNeverSplitAWord() {
    final List<long[]> pieces = List.of(new long[2], new long[3], new long[1], new long[4],
        new long[0], new long[9]);
    // capacity is the limit less the two special tokens
    final List<int[]> windows = TokenVectorsDL.windows(pieces, 8);
    Assertions.assertEquals(3, windows.size());
    Assertions.assertArrayEquals(new int[] {0, 3}, windows.get(0)); // 2 + 3 + 1 = 6
    Assertions.assertArrayEquals(new int[] {3, 5}, windows.get(1)); // 4 + 0
    Assertions.assertArrayEquals(new int[] {5, 6}, windows.get(2)); // 9 alone, over the limit
    Assertions.assertEquals(1, TokenVectorsDL.windows(List.of(new long[1]), 3).size());
  }

  @Test
  void testRejectsInvalidInput() {
    final TokenVectorsDL encoder = tokenizerOnly();
    assertRejects(IllegalArgumentException.class, "vocab must not be null",
        () -> new TokenVectorsDL(null, null, null, true));
    assertRejects(IllegalArgumentException.class, "options must not be null",
        () -> new TokenVectorsDL(null, null, VOCAB, true, null));
    assertRejects(IllegalArgumentException.class, "dimension must be positive",
        () -> new TokenVectorsDL(null, null, VOCAB, true, new InferenceOptions(), 0));
    assertRejects(IllegalArgumentException.class,
        "tokens must not be null or empty", () -> encoder.vectors(null));
    assertRejects(IllegalArgumentException.class,
        "tokens must not be null or empty", () -> encoder.vectors(new String[0]));
    assertRejects(IllegalArgumentException.class, "tokens must not contain null at index 1",
        () -> encoder.vectors(new String[] {"the", null}));
  }

  /**
   * A word's vector is the mean of its pieces' hidden states, and a word without pieces
   * gets a zero vector. Each window starts with the classification token, ends with the
   * separator token, attends to every position and has one segment.
   */
  @Test
  void testWordVectorsAverageTheirPieces() {
    final List<Tokens> windows = new ArrayList<>();
    final float[][] vectors = pieceIdEncoder(windows)
        .vectors(new String[] {"The", "playing", "", "plays"});

    // the = 3, play ##ing = 4 5, no piece, play ##s = 4 6
    Assertions.assertArrayEquals(new float[][] {{3f}, {4.5f}, {0f}, {5f}}, vectors);
    Assertions.assertEquals(1, windows.size());
    final Tokens window = windows.get(0);
    Assertions.assertArrayEquals(new long[] {CLS, 3, 4, 5, 4, 6, SEP}, window.ids());
    Assertions.assertArrayEquals(new long[] {1, 1, 1, 1, 1, 1, 1}, window.mask());
    Assertions.assertArrayEquals(new long[7], window.types());
  }

  /**
   * A sentence with more pieces than one encoder input holds is encoded in windows of at
   * most {@link TokenVectorsDL#MAX_PIECES} pieces, split between words, and every word
   * keeps the vector of its own pieces across the window boundary.
   */
  @Test
  void testLongSentencesAreEncodedInWindows() {
    // "the playing plays" repeats with 1 + 2 + 2 = 5 pieces, so the first 102 repeats,
    // 306 words, fill the 510 pieces a window has between its two special tokens.
    final String[] pattern = {"the", "playing", "plays"};
    final float[] means = {3f, 4.5f, 5f};
    final String[] words = new String[400];
    for (int w = 0; w < words.length; w++) {
      words[w] = pattern[w % pattern.length];
    }
    final List<Tokens> windows = new ArrayList<>();
    final float[][] vectors = pieceIdEncoder(windows).vectors(words);

    Assertions.assertEquals(2, windows.size());
    Assertions.assertEquals(TokenVectorsDL.MAX_PIECES, windows.get(0).ids().length);
    // the remaining 94 words have 31 * 5 + 1 = 156 pieces
    Assertions.assertEquals(156 + 2, windows.get(1).ids().length);
    for (final Tokens window : windows) {
      final long[] ids = window.ids();
      Assertions.assertEquals(CLS, ids[0]);
      Assertions.assertEquals(SEP, ids[ids.length - 1]);
    }
    Assertions.assertEquals(3, windows.get(1).ids()[1], "the second window starts at a word");
    Assertions.assertEquals(words.length, vectors.length);
    for (int w = 0; w < words.length; w++) {
      Assertions.assertArrayEquals(new float[] {means[w % means.length]}, vectors[w],
          "word " + w);
    }
  }

  /**
   * A word with more pieces than a window holds gets a window of its own and the mean of
   * the pieces that fit; its neighbors are encoded in windows of their own.
   */
  @Test
  void testAWordLongerThanAWindowIsCutToTheWindow() {
    final char[] periods = new char[600];
    Arrays.fill(periods, '.');
    final List<Tokens> windows = new ArrayList<>();
    final float[][] vectors = pieceIdEncoder(windows)
        .vectors(new String[] {"the", new String(periods), "playing"});

    Assertions.assertEquals(3, windows.size());
    Assertions.assertArrayEquals(new long[] {CLS, 3, SEP}, windows.get(0).ids());
    Assertions.assertEquals(TokenVectorsDL.MAX_PIECES, windows.get(1).ids().length);
    Assertions.assertArrayEquals(new long[] {CLS, 4, 5, SEP}, windows.get(2).ids());
    Assertions.assertArrayEquals(new float[][] {{3f}, {7f}, {4.5f}}, vectors);
  }

  /**
   * The inference options decide which inputs the model receives, and they are copied
   * when the encoder is built, so later changes to the options object have no effect.
   */
  @Test
  void testInferenceOptionsAreCopiedAtConstruction() {
    final InferenceOptions options = new InferenceOptions();
    options.setIncludeAttentionMask(false);
    options.setIncludeTokenTypeIds(false);
    final List<String> inputs = new ArrayList<>();
    final TokenVectorsDL encoder = pieceIdEncoder(options, 1, new ArrayList<>(), inputs);
    options.setIncludeAttentionMask(true);
    options.setIncludeTokenTypeIds(true);
    encoder.vectors(new String[] {"the"});
    pieceIdEncoder(new InferenceOptions(), 1, new ArrayList<>(), inputs)
        .vectors(new String[] {"the"});

    Assertions.assertEquals(List.of("mask=false types=false", "mask=true types=true"),
        inputs);
  }

  /** A model whose hidden states differ from the declared dimension is rejected. */
  @Test
  void testRejectsHiddenStatesOfAnotherDimension() {
    final TokenVectorsDL encoder = new TokenVectorsDL(null, null, VOCAB, true,
        new InferenceOptions(), 3) {
      @Override
      Object infer(Tokens window, InferenceSettings settings) {
        return new float[][][] {new float[window.ids().length][2]};
      }
    };
    assertRejects(IllegalStateException.class, "token encoder returned dimension 2, expected 3",
        () -> encoder.vectors(new String[] {"the"}));
  }

  @Test
  void testRejectsInvalidEncoderOutput() {
    assertRejects(IllegalStateException.class, "token encoder output must contain one float matrix",
        () -> TokenVectorsDL.hiddenFromOutput(null, 3));
    assertRejects(IllegalStateException.class, "token encoder output must contain one float matrix",
        () -> TokenVectorsDL.hiddenFromOutput(new float[0][][], 3));
    assertRejects(IllegalStateException.class, "token encoder returned 2 positions, expected 3",
        () -> TokenVectorsDL.hiddenFromOutput(new float[][][] {{{1}, {2}}}, 3));
    assertRejects(IllegalStateException.class,
        "token encoder returned dimension 2 at position 1, expected 1",
        () -> TokenVectorsDL.hiddenFromOutput(new float[][][] {{{1}, {2, 3}, {4}}}, 3));
    assertRejects(IllegalStateException.class,
        "token encoder returned an empty vector at position 0",
        () -> TokenVectorsDL.hiddenFromOutput(new float[][][] {{{}, {}, {}}}, 3));
    assertRejects(IllegalStateException.class,
        "token encoder returned a non-finite value at position 1, dimension 0",
        () -> TokenVectorsDL.hiddenFromOutput(
            new float[][][] {{{1}, {Float.NaN}, {3}}}, 3));

    final float[][] expected = {{1, 2}, {3, 4}, {5, 6}};
    Assertions.assertSame(expected,
        TokenVectorsDL.hiddenFromOutput(new float[][][] {expected}, 3));
  }

  @Test
  void testMeanDoesNotOverflowForFiniteHiddenValues() {
    final float[] mean = TokenVectorsDL.mean(
        new float[][] {{Float.MAX_VALUE}, {Float.MAX_VALUE}}, 0, 2);

    Assertions.assertEquals(Float.MAX_VALUE, mean[0]);
    Assertions.assertTrue(Float.isFinite(mean[0]));
  }

  @Test
  @EnabledIfSystemProperty(named = ENCODER_DIR_PROPERTY, matches = ".+")
  void testEncoderAlignsOneVectorPerWordInContext() throws OrtException, IOException {
    final File directory = new File(System.getProperty(ENCODER_DIR_PROPERTY));
    try (TokenVectorsDL encoder = new TokenVectorsDL(new File(directory, "model.onnx"),
        new File(directory, "vocab.txt"))) {
      final float[][] vectors = encoder.vectors(
          new String[] {"The", "bank", "approved", "the", "loan", "."});
      Assertions.assertEquals(6, vectors.length);
      Assertions.assertEquals(vectors[0].length, encoder.dimension());
      for (final float[] vector : vectors) {
        Assertions.assertEquals(vectors[0].length, vector.length);
      }
      final float[][] river = encoder.vectors(
          new String[] {"The", "bank", "of", "the", "river", "flooded", "."});
      // the same word in two contexts gets two vectors, and both differ from a neighbor
      Assertions.assertTrue(cosine(vectors[1], river[1]) < 0.999);
      Assertions.assertTrue(cosine(vectors[1], river[1]) > cosine(vectors[1], vectors[2]));
      // a very long sentence is encoded in windows, one vector per word
      final String[] words = new String[1200];
      Arrays.fill(words, "unbelievable");
      Assertions.assertEquals(words.length, encoder.vectors(words).length);
    }
  }

  private double cosine(float[] u, float[] v) {
    double dot = 0;
    double uu = 0;
    double vv = 0;
    for (int d = 0; d < u.length; d++) {
      dot += u[d] * v[d];
      uu += u[d] * u[d];
      vv += v[d] * v[d];
    }
    return dot / Math.sqrt(uu * vv);
  }

  /** Asserts that {@code call} throws {@code type} with exactly {@code message}. */
  private static <T extends Throwable> T assertRejects(Class<T> type, String message,
      Executable call) {
    final T thrown = Assertions.assertThrows(type, call);
    Assertions.assertEquals(message, thrown.getMessage());
    return thrown;
  }
}
