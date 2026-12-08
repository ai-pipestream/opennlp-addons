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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks segmentation rules that the trained fixture models do not exercise, on hand-encoded
 * models: unused pieces, unknown runs, byte fallback, and control pieces. Unless a test says
 * otherwise, the expected pieces are those of the reference sentencepiece library, with its
 * UTF-8 offsets converted to UTF-16.
 */
class SentencePieceSegmentationTest {

  private static final int UNUSED = ModelProtoReader.RawModel.TYPE_UNUSED;
  private static final int BPE = ModelProtoReader.RawModel.MODEL_TYPE_BPE;

  /**
   * A BPE merge may produce an unused piece; if no later merge absorbs it, it is split back into
   * the two pieces it was merged from.
   */
  @Test
  void testBpeSplitsAnUnusedPieceBackUnlessALaterMergeAbsorbsIt() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("▁", -1)
        .normal("a", -2)
        .normal("b", -3)
        .normal("c", -4)
        .piece("ab", -0.5f, UNUSED)
        .normal("abc", -1.5f)
        .modelType(BPE)
        .addDummyPrefix(false)
        .load();

    assertEquals(List.of(new SubwordPiece("abc", 6, 0, 3)), tokenizer.encode("abc"));
    assertEquals(List.of(new SubwordPiece("a", 2, 0, 1), new SubwordPiece("b", 3, 1, 2)),
        tokenizer.encode("ab"));
  }

  /** A unigram model never uses an unused piece, whatever its score. */
  @Test
  void testUnigramNeverUsesAnUnusedPiece() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", -2)
        .normal("b", -3)
        .piece("ab", 5, UNUSED)
        .addDummyPrefix(false)
        .load();

    assertEquals(List.of(new SubwordPiece("a", 1, 0, 1), new SubwordPiece("b", 2, 1, 2)),
        tokenizer.encode("ab"));
    assertEquals(3, tokenizer.pieceToId("ab"));
  }

  /**
   * Without byte fallback, adjacent characters that no piece covers become one unknown piece
   * holding their normalized text and spanning all of them.
   */
  @Test
  void testAdjacentUnknownCharactersFormOnePiece() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", -1)
        .normal("▁", -1)
        .load();

    assertEquals(List.of(
        new SubwordPiece("▁", 2, 0, 0),
        new SubwordPiece("a", 1, 0, 1),
        new SubwordPiece("xyz", 0, 1, 4),
        new SubwordPiece("▁", 2, 4, 5),
        new SubwordPiece("a", 1, 5, 6),
        new SubwordPiece("éè", 0, 6, 8)), tokenizer.encode("axyz aéè"));
  }

  /**
   * A BPE model with no piece to merge into still loads, as in the reference, and its whole text
   * is one unknown piece.
   */
  @Test
  void testBpeModelWithOnlyTheUnknownPieceLoads() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .modelType(BPE)
        .load();

    assertEquals(List.of(new SubwordPiece("▁a▁b", 0, 0, 3)),
        tokenizer.encode("a b"));
  }

  /**
   * With byte fallback, each character no piece covers becomes the pieces of its UTF-8 bytes.
   * The last of them spans the character; the others have an empty span at its start.
   */
  @Test
  void testByteFallbackSpansTheCharacterWithItsLastByte() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .bytePieces()
        .normal("a", -1)
        .normal("▁", -1)
        .byteFallback()
        .load();

    assertEquals(List.of(
        new SubwordPiece("▁", 258, 0, 0),
        new SubwordPiece("a", 257, 0, 1),
        new SubwordPiece("<0xC3>", 196, 1, 1),
        new SubwordPiece("<0xA9>", 170, 1, 2),
        new SubwordPiece("<0x78>", 121, 2, 3)), tokenizer.encode("aéx"));
    assertTrue(tokenizer.isByte(196));
    assertFalse(tokenizer.isByte(257));
  }

  /**
   * A unigram model never matches a control piece in the text: {@code <s>} written there is
   * unknown text. The control piece keeps its id for {@code pieceToId}.
   */
  @Test
  void testUnigramNeverMatchesAControlPieceInText() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .piece("<s>", 0, ModelProtoBuilder.CONTROL)
        .normal("a", -1)
        .normal("▁", -1)
        .load();

    assertEquals(List.of(
        new SubwordPiece("▁", 3, 0, 0),
        new SubwordPiece("a", 2, 0, 1),
        new SubwordPiece("<s>", 0, 1, 4),
        new SubwordPiece("a", 2, 4, 5)), tokenizer.encode("a<s>a"));
    assertEquals(1, tokenizer.pieceToId("<s>"));
    assertTrue(tokenizer.isControl(1));
  }

  /**
   * In a BPE model, a control piece of one character is what that character's symbol looks up.
   * It is emitted with its id and an empty span where the character starts. The reference
   * library fails to encode such a text with offsets; its encoding into ids gives the same ids.
   */
  @Test
  void testBpeEmitsAOneCharacterControlPieceWithAnEmptySpan() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .piece("#", 0, ModelProtoBuilder.CONTROL)
        .normal("a", -1)
        .normal("▁", -1)
        .modelType(BPE)
        .load();

    assertEquals(List.of(
        new SubwordPiece("▁", 3, 0, 0),
        new SubwordPiece("a", 2, 0, 1),
        new SubwordPiece("#", 1, 1, 1),
        new SubwordPiece("a", 2, 2, 3)), tokenizer.encode("a#a"));
  }

  /**
   * A unigram model keeps its reserved pieces apart from the pieces it segments with, so a
   * control piece and a normal piece may share their text, as the reference allows. The normal
   * piece is matched in the text; {@code pieceToId} gives the control piece, as in the reference.
   */
  @Test
  void testUnigramControlPieceMayShareItsTextWithANormalPiece() throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .piece("<s>", 0, ModelProtoBuilder.CONTROL)
        .normal("<s>", -1)
        .normal("a", -1)
        .load();

    assertEquals(List.of(
        new SubwordPiece("\u2581", 0, 0, 0),
        new SubwordPiece("a", 3, 0, 1),
        new SubwordPiece("<s>", 2, 1, 4)), tokenizer.encode("a<s>"));
    assertEquals(1, tokenizer.pieceToId("<s>"));
  }
}
