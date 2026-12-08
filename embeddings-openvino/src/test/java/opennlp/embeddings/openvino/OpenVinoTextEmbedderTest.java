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
package opennlp.embeddings.openvino;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.embeddings.EmbeddingException;
import opennlp.tools.util.InvalidFormatException;

import static opennlp.embeddings.openvino.FakeOpenVino.DYNAMIC;
import static opennlp.embeddings.openvino.FakeOpenVino.port;
import static opennlp.embeddings.openvino.FakeOpenVino.settings;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OpenVinoTextEmbedderTest {

  private static final int F32 = FloatFormat.F32.code();
  private static final int I64 = OpenVinoLibrary.ELEMENT_I64;

  @ParameterizedTest
  @CsvSource({
      "AUTO, true, false, true, LONGEST",
      "AUTO, false, false, true, EXACT_LENGTH",
      "AUTO, true, true, true, EXACT_LENGTH",
      "AUTO, true, false, false, EXACT_LENGTH",
      "EXACT_LENGTH, true, false, false, EXACT_LENGTH",
      "LONGEST, false, true, true, LONGEST",
      "MAX_LENGTH, true, false, true, MAX_LENGTH"})
  void paddingIsResolved(final PaddingStrategy requested, final boolean hasMask,
      final boolean pooledOutput, final boolean hasPadToken, final PaddingStrategy expected) {
    assertEquals(expected,
        OpenVinoTextEmbedder.resolvePadding(requested, hasMask, pooledOutput, hasPadToken));
  }

  @ParameterizedTest
  @CsvSource({"LONGEST", "MAX_LENGTH"})
  void paddingNeedsAPaddingToken(final PaddingStrategy requested) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> OpenVinoTextEmbedder.resolvePadding(requested, true, false, false));
    assertEquals("padding " + requested + " needs a padding token, but the vocabulary has none",
        e.getMessage());
  }

  @Test
  void aPooledSentenceEmbeddingOutputWins() throws InvalidFormatException {
    final OpenVinoLibrary.Port pooled = new OpenVinoLibrary.Port(1, "sentence_embedding", F32,
        2, 384);
    assertSame(pooled, OpenVinoTextEmbedder.selectOutput(List.of(
        new OpenVinoLibrary.Port(0, "last_hidden_state", F32, 3, 384), pooled)));
  }

  @Test
  void theFirstTokenOutputWinsOverOtherPooledOutputs() throws InvalidFormatException {
    final OpenVinoLibrary.Port tokens = new OpenVinoLibrary.Port(1, "hidden", F32, 3, -1);
    assertSame(tokens, OpenVinoTextEmbedder.selectOutput(List.of(
        new OpenVinoLibrary.Port(0, "pooler_output", F32, 2, 384), tokens,
        new OpenVinoLibrary.Port(2, "later", F32, 3, 384))));
  }

  @Test
  void aPooledOutputIsTheLastResort() throws InvalidFormatException {
    final OpenVinoLibrary.Port pooled = new OpenVinoLibrary.Port(1, "pooler_output",
        FloatFormat.F16.code(), 2, 384);
    assertSame(pooled, OpenVinoTextEmbedder.selectOutput(List.of(
        new OpenVinoLibrary.Port(0, "ids", I64, 3, 384), pooled)));
  }

  @Test
  void aModelWithoutAFloatOutputOfRankTwoOrThreeIsRejected() {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> OpenVinoTextEmbedder.selectOutput(List.of(
            new OpenVinoLibrary.Port(0, "logits", F32, 4, 2),
            new OpenVinoLibrary.Port(1, "ids", I64, 2, 2),
            new OpenVinoLibrary.Port(2, "dynamic", F32, -1, -1))));
    assertEquals("The model has no output of shape [batch, hidden] or [batch, tokens, hidden]",
        e.getMessage());
  }

  /** The mean of the token vectors of "hello world", ids [2, 4, 5, 3] at positions 0 to 3. */
  private static final float[] HELLO_WORLD = {3.5f, 1.5f, 2f, 3f};

  /** The mean of the token vectors of "hello", ids [2, 4, 3] at positions 0 to 2. */
  private static final float[] HELLO = {3f, 1f, 2f, 3f};

  /** The mean of the token vectors of "", ids [2, 3] at positions 0 and 1. */
  private static final float[] EMPTY = {2.5f, 0.5f, 2f, 3f};

  private static EmbedderSettings meanOf(final PaddingStrategy padding) {
    return settings(Pooling.MEAN, false, 512, padding);
  }

  @Test
  void meanPoolingAveragesTheTokenVectors() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertArrayEquals(HELLO_WORLD, embedder.embed("Hello WORLD"));
      final Map<String, long[][]> inputs = fake.lastInputs();
      assertArrayEquals(new long[][] {{2, 4, 5, 3}}, inputs.get("input_ids"));
      assertArrayEquals(new long[][] {{1, 1, 1, 1}}, inputs.get("attention_mask"));
      assertArrayEquals(new long[][] {{0, 0, 0, 0}}, inputs.get("token_type_ids"));
      // Empty text runs as the classification and separator tokens.
      assertArrayEquals(EMPTY, embedder.embed(""));
    }
    fake.verifyAndClose();
  }

  @Test
  void clsPoolingTakesTheFirstTokenVector() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder =
             fake.open(settings(Pooling.CLS, false, 512, PaddingStrategy.AUTO))) {
      assertArrayEquals(new float[] {2f, 0f, 2f, 3f}, embedder.embed("hello world"));
    }
    fake.verifyAndClose();
  }

  @Test
  void normalizedVectorsHaveUnitLengthAndKeepTheirDirection() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder =
             fake.open(settings(Pooling.MEAN, true, 512, PaddingStrategy.AUTO))) {
      final float[] vector = embedder.embed("hello world");
      double squares = 0;
      double dot = 0;
      for (int d = 0; d < vector.length; d++) {
        squares += (double) vector[d] * vector[d];
        dot += (double) vector[d] * HELLO_WORLD[d];
      }
      assertEquals(1.0, squares, 1e-6);
      // The norm of HELLO_WORLD is the square root of 3.5^2 + 1.5^2 + 2^2 + 3^2 = 27.5.
      assertEquals(Math.sqrt(27.5), dot, 1e-5);
    }
    fake.verifyAndClose();
  }

  @ParameterizedTest
  @EnumSource(Pooling.class)
  void aSentenceEmbeddingOutputIsReadAsItIsWhateverThePooling(final Pooling pooling)
      throws IOException {
    final FakeOpenVino fake = new FakeOpenVino(FakeOpenVino.bertInputs(FakeOpenVino.I64),
        List.of(port("last_hidden_state", FakeOpenVino.F32, DYNAMIC, DYNAMIC, 4),
            port("sentence_embedding", FakeOpenVino.F32, DYNAMIC, 4)));
    try (OpenVinoTextEmbedder embedder =
             fake.open(settings(pooling, false, 512, PaddingStrategy.AUTO))) {
      // Four attended tokens whose ids sum to 2 + 4 + 5 + 3 = 14.
      assertArrayEquals(new float[] {4f, 14f, 2f, 3f}, embedder.embed("hello world"));
      // A pooled output may ignore the attention mask, so auto does not pad.
      assertEquals(PaddingStrategy.EXACT_LENGTH, embedder.padding());
    }
    fake.verifyAndClose();
  }

  @ParameterizedTest
  @ValueSource(ints = {FakeOpenVino.F16, FakeOpenVino.BF16})
  void halfPrecisionOutputsAreWidened(final int elementType) throws IOException {
    final FakeOpenVino fake = new FakeOpenVino(FakeOpenVino.bertInputs(FakeOpenVino.I64),
        List.of(port("last_hidden_state", elementType, DYNAMIC, DYNAMIC, 4)));
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertArrayEquals(HELLO_WORLD, embedder.embed("hello world"));
    }
    fake.verifyAndClose();
  }

  @Test
  void int32InputsAreFilledAndMatchedByName() throws IOException {
    final List<FakeOpenVino.PortSpec> bert = FakeOpenVino.bertInputs(FakeOpenVino.I32);
    final FakeOpenVino fake = new FakeOpenVino(List.of(bert.get(2), bert.get(1), bert.get(0)),
        List.of(port("last_hidden_state", FakeOpenVino.F32, DYNAMIC, DYNAMIC, 4)));
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.LONGEST))) {
      assertArrayEquals(new float[][] {HELLO_WORLD, HELLO},
          embedder.embedAll(List.of("hello world", "hello")));
      final Map<String, long[][]> inputs = fake.lastInputs();
      assertArrayEquals(new long[][] {{2, 4, 3, 0}, {2, 4, 5, 3}}, inputs.get("input_ids"));
      assertArrayEquals(new long[][] {{1, 1, 1, 0}, {1, 1, 1, 1}}, inputs.get("attention_mask"));
      assertArrayEquals(new long[][] {{0, 0, 0, 0}, {0, 0, 0, 0}}, inputs.get("token_type_ids"));
    }
    fake.verifyAndClose();
  }

  @Test
  void aModelWithOnlyTokenIdsIsNotPaddedByDefault() throws IOException {
    final FakeOpenVino fake = new FakeOpenVino(
        List.of(port("input_ids", FakeOpenVino.I64, DYNAMIC, DYNAMIC)),
        List.of(port("last_hidden_state", FakeOpenVino.F32, DYNAMIC, DYNAMIC, 4)));
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertEquals(PaddingStrategy.EXACT_LENGTH, embedder.padding());
      assertArrayEquals(new float[][] {HELLO, HELLO_WORLD},
          embedder.embedAll(List.of("hello", "hello world")));
      assertEquals(Set.of("input_ids"), fake.lastInputs().keySet());
    }
    fake.verifyAndClose();
  }

  @Test
  void longestPaddingRunsTextsOfMixedLengthsInOneInference() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertEquals(PaddingStrategy.LONGEST, embedder.padding());
      assertArrayEquals(new float[][] {HELLO_WORLD, HELLO, EMPTY},
          embedder.embedAll(List.of("hello world", "hello", "")));
      assertEquals(1, fake.inferenceShapes().size());
      assertArrayEquals(new long[] {3, 4}, fake.inferenceShapes().get(0));
      // Ordered by length, padded with the [PAD] id 0 and masked out.
      assertArrayEquals(new long[][] {{2, 3, 0, 0}, {2, 4, 3, 0}, {2, 4, 5, 3}},
          fake.lastInputs().get("input_ids"));
      assertArrayEquals(new long[][] {{1, 1, 0, 0}, {1, 1, 1, 0}, {1, 1, 1, 1}},
          fake.lastInputs().get("attention_mask"));
    }
    fake.verifyAndClose();
  }

  @Test
  void exactLengthRunsOneInferencePerTokenizedLength() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.EXACT_LENGTH))) {
      assertArrayEquals(new float[][] {HELLO, HELLO_WORLD, HELLO},
          embedder.embedAll(List.of("hello", "hello world", "hello")));
      assertEquals(2, fake.inferenceShapes().size());
      assertArrayEquals(new long[] {2, 3}, fake.inferenceShapes().get(0));
      assertArrayEquals(new long[] {1, 4}, fake.inferenceShapes().get(1));
    }
    fake.verifyAndClose();
  }

  @Test
  void maxLengthPadsSingleCallsAndBatchesToTheMaximum() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder =
             fake.open(settings(Pooling.MEAN, false, 6, PaddingStrategy.MAX_LENGTH))) {
      assertArrayEquals(HELLO, embedder.embed("hello"));
      assertArrayEquals(new long[][] {{2, 4, 3, 0, 0, 0}}, fake.lastInputs().get("input_ids"));
      assertArrayEquals(new float[][] {HELLO, HELLO_WORLD},
          embedder.embedAll(List.of("hello", "hello world")));
      assertArrayEquals(new long[] {2, 6}, fake.inferenceShapes().get(1));
    }
    fake.verifyAndClose();
  }

  @Test
  void textLongerThanTheMaximumIsTruncatedKeepingTheSeparator() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder =
             fake.open(settings(Pooling.MEAN, false, 3, PaddingStrategy.AUTO))) {
      assertArrayEquals(HELLO, embedder.embed("hello world world"));
      assertArrayEquals(new long[][] {{2, 4, 3}}, fake.lastInputs().get("input_ids"));
    }
    fake.verifyAndClose();
  }

  @Test
  void aDeclaredHiddenSizeIsTheDimensionWithoutAnInference() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(384);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertEquals(384, embedder.dimension());
      assertEquals(0, fake.inferenceShapes().size());
      assertEquals(0, fake.calls("ov_compiled_model_create_infer_request"));
    }
    fake.verifyAndClose();
  }

  @ParameterizedTest
  @CsvSource({"AUTO, 2", "MAX_LENGTH, 8"})
  void aDynamicHiddenSizeIsProbedWithEmptyText(final PaddingStrategy padding, final long width)
      throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(DYNAMIC);
    fake.dynamicHidden(6);
    try (OpenVinoTextEmbedder embedder = fake.open(settings(Pooling.MEAN, false, 8, padding))) {
      assertEquals(6, embedder.dimension());
      assertEquals(1, fake.inferenceShapes().size());
      assertArrayEquals(new long[] {1, width}, fake.inferenceShapes().get(0));
      assertEquals(6, embedder.embed("hello").length);
      // The request of the probe is reused.
      assertEquals(1, fake.calls("ov_compiled_model_create_infer_request"));
    }
    fake.verifyAndClose();
  }

  @Test
  void embedAllOfNoTextsRunsNoInference() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertArrayEquals(new float[0][], embedder.embedAll(List.of()));
      assertEquals(0, fake.inferenceShapes().size());
    }
    fake.verifyAndClose();
  }

  @Test
  void nullArgumentsAreRejectedBeforeAnyInference() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      assertEquals("text must not be null", assertThrows(IllegalArgumentException.class,
          () -> embedder.embed(null)).getMessage());
      assertEquals("texts must not be null", assertThrows(IllegalArgumentException.class,
          () -> embedder.embedAll(null)).getMessage());
      assertEquals("texts[1] must not be null", assertThrows(IllegalArgumentException.class,
          () -> embedder.embedAll(Arrays.asList("hello", null))).getMessage());
      assertEquals(0, fake.inferenceShapes().size());
    }
    fake.verifyAndClose();
  }

  @Test
  void closeFreesEveryNativeObjectOnceAndEndsUse() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    final OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO));
    embedder.embed("hello");
    embedder.close();
    embedder.close();
    assertEquals(1, fake.calls("ov_infer_request_free"));
    assertEquals(1, fake.calls("ov_compiled_model_free"));
    assertEquals(1, fake.calls("ov_core_free"));
    assertEquals("The embedder is closed", assertThrows(IllegalStateException.class,
        () -> embedder.embed("hello")).getMessage());
    assertEquals("The embedder is closed", assertThrows(IllegalStateException.class,
        () -> embedder.embedAll(List.of("hello"))).getMessage());
    assertEquals(4, embedder.dimension());
    fake.verifyAndClose();
  }

  @Test
  void aFailedInferenceIsAnEmbeddingExceptionAndTheRequestIsReused() throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      fake.fail("ov_infer_request_infer", FakeOpenVino.GENERAL_ERROR, "device lost");
      final EmbeddingException e =
          assertThrows(EmbeddingException.class, () -> embedder.embed("hello"));
      assertEquals("OpenVINO inference failed.", e.getMessage());
      assertEquals("ov_infer_request_infer failed with status -1 (GENERAL_ERROR): device lost",
          assertInstanceOf(IllegalStateException.class, e.getCause()).getMessage());
      assertThrows(EmbeddingException.class, () -> embedder.embedAll(List.of("hello")));
      fake.succeed("ov_infer_request_infer");
      assertArrayEquals(HELLO, embedder.embed("hello"));
      assertEquals(1, fake.calls("ov_compiled_model_create_infer_request"));
    }
    fake.verifyAndClose();
  }

  @ParameterizedTest
  @MethodSource
  void anUnexpectedOutputTensorIsAnEmbeddingException(final int type, final long[] shape,
      final String message) throws IOException {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      fake.forceOutput(type, shape);
      final EmbeddingException e =
          assertThrows(EmbeddingException.class, () -> embedder.embed("hello world"));
      assertEquals(message, e.getCause().getMessage());
    }
    fake.verifyAndClose();
  }

  static Stream<Arguments> anUnexpectedOutputTensorIsAnEmbeddingException() {
    final String prefix = "The output last_hidden_state has shape ";
    return Stream.of(
        Arguments.of(FakeOpenVino.F32, new long[] {1, 3, 4},
            prefix + "[1, 3, 4] for 1 inputs of 4 tokens"),
        Arguments.of(FakeOpenVino.F32, new long[] {2, 4, 4},
            prefix + "[2, 4, 4] for 1 inputs of 4 tokens"),
        Arguments.of(FakeOpenVino.F32, new long[] {1, 4, 5},
            prefix + "[1, 4, 5] for 1 inputs of 4 tokens"),
        Arguments.of(FakeOpenVino.F32, new long[] {1, 4},
            prefix + "[1, 4] for 1 inputs of 4 tokens"),
        Arguments.of(FakeOpenVino.I32, new long[] {1, 4, 4},
            "The output last_hidden_state is not of element type F32, F16 or BF16"));
  }

  @ParameterizedTest
  @MethodSource
  void aModelThatIsNotASentenceEncoderIsRejectedAndFreed(final List<FakeOpenVino.PortSpec> inputs,
      final List<FakeOpenVino.PortSpec> outputs, final String message) {
    final FakeOpenVino fake = new FakeOpenVino(inputs, outputs);
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> fake.open(meanOf(PaddingStrategy.AUTO)));
    assertEquals(message, e.getMessage());
    fake.verifyAndClose();
  }

  static Stream<Arguments> aModelThatIsNotASentenceEncoderIsRejectedAndFreed() {
    final List<FakeOpenVino.PortSpec> tokens =
        List.of(port("last_hidden_state", FakeOpenVino.F32, DYNAMIC, DYNAMIC, 4));
    return Stream.of(
        Arguments.of(List.of(port("pixel_values", FakeOpenVino.F32, 1, 3, 224, 224)), tokens,
            "The model input pixel_values is not one of "
                + "[input_ids, attention_mask, token_type_ids]"),
        Arguments.of(List.of(port("input_ids", FakeOpenVino.F32, DYNAMIC, DYNAMIC)), tokens,
            "The model input input_ids must be of element type I64 or I32, but is of type 4"),
        Arguments.of(List.of(port("attention_mask", FakeOpenVino.I64, DYNAMIC, DYNAMIC)), tokens,
            "The model has no input_ids input"),
        Arguments.of(FakeOpenVino.bertInputs(FakeOpenVino.I64),
            List.of(port("logits", FakeOpenVino.F32, DYNAMIC, 2, 2, 2)),
            "The model has no output of shape [batch, hidden] or [batch, tokens, hidden]"));
  }

  @Test
  void paddingWithoutAPaddingTokenIsRejectedAndFreed() {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    final WordpieceVocabulary noPad =
        new WordpieceVocabulary(Map.of("[UNK]", 0, "[CLS]", 1, "[SEP]", 2), true);
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> OpenVinoTextEmbedder.open(fake.library(), FakeOpenVino.MODEL, noPad,
            meanOf(PaddingStrategy.LONGEST)));
    assertEquals("padding LONGEST needs a padding token, but the vocabulary has none",
        e.getMessage());
    fake.verifyAndClose();
  }

  @Test
  void aFailedCompilationFreesTheCore() {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    fake.fail("ov_core_compile_model_from_file", FakeOpenVino.GENERAL_ERROR,
        "Device with \"NPU\" name is not registered in the OpenVINO Runtime");
    final IllegalStateException e = assertThrows(IllegalStateException.class,
        () -> fake.open(meanOf(PaddingStrategy.AUTO)));
    assertEquals("ov_core_compile_model_from_file failed with status -1 (GENERAL_ERROR): Device "
        + "with \"NPU\" name is not registered in the OpenVINO Runtime", e.getMessage());
    assertEquals(1, fake.calls("ov_core_free"));
    fake.verifyAndClose();
  }

  @Test
  void aFailedDimensionProbeFreesEverything() {
    final FakeOpenVino fake = FakeOpenVino.bert(DYNAMIC);
    fake.fail("ov_infer_request_infer", FakeOpenVino.GENERAL_ERROR, "probe failed");
    final IllegalStateException e = assertThrows(IllegalStateException.class,
        () -> fake.open(meanOf(PaddingStrategy.AUTO)));
    assertEquals("ov_infer_request_infer failed with status -1 (GENERAL_ERROR): probe failed",
        e.getMessage());
    assertEquals(1, fake.calls("ov_infer_request_free"));
    fake.verifyAndClose();
  }

  @Test
  void concurrentCallsUseAnInferRequestEach() throws Exception {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    fake.inferenceDelay(5);
    final int threads = 4;
    try (OpenVinoTextEmbedder embedder = fake.open(meanOf(PaddingStrategy.AUTO))) {
      final ExecutorService executor = Executors.newFixedThreadPool(threads);
      try {
        final List<Future<float[]>> futures = new ArrayList<>();
        for (int call = 0; call < 32; call++) {
          final String text = call % 2 == 0 ? "hello" : "hello world";
          futures.add(executor.submit(() -> embedder.embed(text)));
        }
        for (int call = 0; call < futures.size(); call++) {
          assertArrayEquals(call % 2 == 0 ? HELLO : HELLO_WORLD, futures.get(call).get());
        }
      } finally {
        executor.shutdown();
      }
      final int requests = fake.calls("ov_compiled_model_create_infer_request");
      assertTrue(requests >= 1 && requests <= threads, requests + " requests");
    }
    fake.verifyAndClose();
  }
}
