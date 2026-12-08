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
import java.nio.charset.StandardCharsets;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the precompiled character map of hand-encoded models: which maps load, and how their
 * rules rewrite text. The expected outputs are those of the reference sentencepiece library for
 * the same maps.
 */
class SentencePieceCharsMapTest {

  private static final byte[] X = "x\0".getBytes(StandardCharsets.US_ASCII);

  /**
   * Builds a unigram model over a few letters with the given character map.
   *
   * @param charsMap The serialized character map.
   * @return The model builder.
   */
  private ModelProtoBuilder model(byte[] charsMap) {
    return new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", -1)
        .normal("b", -2)
        .normal("c", -2)
        .normal("▁", -1)
        .charsMap(charsMap);
  }

  /**
   * The rule for "a" ends at a unit that is no leaf but whose bits, read as a replacement offset,
   * lie past the replacement strings even when added to the trie size. The trie needs 2^21 units
   * for that unit to keep its children inside it. Such a value names no replacement, so "a" stays.
   */
  @Test
  void testReplacementOffsetNearIntegerMaxValueIsNoRule() throws IOException {
    final int[] units = new int[1 << 21];
    System.arraycopy(ModelProtoBuilder.ruleForA(0), 0, units, 0, 256);
    units[0x10] = 0x7F800000;
    final SentencePieceTokenizer tokenizer =
        model(ModelProtoBuilder.charsMap(units, X)).load();

    assertEquals("▁abc▁a", tokenizer.normalize("abc a").toString());
  }
}
