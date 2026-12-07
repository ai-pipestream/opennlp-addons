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

import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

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
}
