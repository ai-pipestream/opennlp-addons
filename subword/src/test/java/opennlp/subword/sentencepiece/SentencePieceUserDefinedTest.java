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
package opennlp.subword.sentencepiece;

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Test;

import opennlp.tools.tokenize.SubwordPiece;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks how user-defined symbols take part in segmentation, on hand-encoded models. The expected
 * pieces are those of the reference sentencepiece library for the same models.
 */
class SentencePieceUserDefinedTest {

  /**
   * The reference scores a user-defined symbol of {@code n} bytes {@code 0.1 * (n - 1)}, worked
   * out in double and stored as float: 0.9f for ten bytes. A normal piece scored one float step
   * above that, followed by a one-byte symbol scored zero, beats the ten-byte symbol.
   */
  @Test
  void testUserDefinedScoreIsRoundedFromDouble() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("abcdefghi", Math.nextUp(0.9f))
        .piece("abcdefghij", 0, ModelProtoBuilder.USER_DEFINED)
        .piece("j", 0, ModelProtoBuilder.USER_DEFINED)
        .normal("z", -5)
        .addDummyPrefix(false)
        .load();

    // The normalizer passes a user-defined symbol through as one block, so a piece inside it
    // that does not reach its end has an empty span at its start.
    assertEquals(List.of(new SubwordPiece("abcdefghi", 1, 0, 0), new SubwordPiece("j", 3, 0, 10)),
        tokenizer.encode("abcdefghij"));
  }
}
