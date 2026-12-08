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

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.tokenize.SubwordPiece;
import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Malformed-model rejection and concurrent encoding checks.
 */
class SentencePieceModelValidationTest {

  @Test
  void testNullAndEmptyInputAreRejected() {
    assertEquals("modelFile must not be null", assertThrows(IllegalArgumentException.class,
        () -> SentencePieceTokenizer.load((Path) null)).getMessage());
    assertEquals("in must not be null", assertThrows(IllegalArgumentException.class,
        () -> SentencePieceTokenizer.load((InputStream) null)).getMessage());
    assertEquals("data must not be null", assertThrows(IllegalArgumentException.class,
        () -> ModelProtoReader.read(null)).getMessage());
    assertEquals("The model defines no pieces.", assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(new byte[0]))).getMessage());
  }

  @Test
  void testGarbageBytesAreRejected() {
    final byte[] garbage = "this is not a model file at all".getBytes(StandardCharsets.UTF_8);
    assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(garbage)));
  }

  @Test
  void testTruncatedModelIsRejected() throws IOException {
    final byte[] modelBytes = readModel();
    final byte[] truncated = Arrays.copyOf(modelBytes, modelBytes.length / 3);
    assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(truncated)));
  }

  /**
   * Verifies that only the unigram (1) and BPE (2) algorithms load: the word (3) and character (4)
   * models the reference also runs are refused, and so are values the format does not define.
   *
   * @param modelType The model type.
   */
  @ParameterizedTest
  @ValueSource(ints = {3, 4, 0, 5})
  void testUnsupportedModelTypeIsRejected(int modelType) {
    final byte[] model = minimalModel(modelType);
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(model)));
    assertEquals("The model type " + modelType
        + " is not supported; only the unigram and BPE algorithms are.", e.getMessage());
  }

  @Test
  void testMissingUnknownPieceIsRejected() {
    final byte[] model = minimalModelWithoutUnk();
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(model)));
    assertEquals("The model defines no unknown piece.", e.getMessage());
  }

  /**
   * Verifies that a unigram model needs a piece to segment with: the reference refuses one whose
   * pieces are all unknown or control pieces.
   */
  @Test
  void testUnigramModelWithoutSegmentablePiecesIsRejected() {
    final ModelProtoBuilder model = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .piece("<s>", 0, ModelProtoBuilder.CONTROL);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class, model::load);

    assertEquals("The unigram model defines no piece of the normal, user-defined or unused type.",
        e.getMessage());
  }

  @Test
  void testMalformedPrecompiledCharsMapIsRejected() {
    // The normalizer spec contains a truncated precompiled character map.
    final byte[] model = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", 0)
        .charsMap(new byte[] {1, 2, 3})
        .build();
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(model)));
    assertEquals("The precompiled character map is truncated.", e.getMessage());
  }

  @Test
  void testCharsMapTrieReferencingAUnitOutsideItIsRejectedOnLoad() {
    // A 256-unit trie whose root unit points its children at unit 1000.
    final int[] units = new int[256];
    units[0] = 1000 << 10;
    final byte[] model = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", 0)
        .charsMap(ModelProtoBuilder.charsMap(units, new byte[] {0}))
        .build();

    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(model)));

    assertEquals("The precompiled character map trie references a unit outside its 256 units.",
        e.getMessage());
  }

  @Test
  void testConcurrentEncodingIsConsistent() throws Exception {
    final SentencePieceTokenizer tokenizer = SentencePieceFixtures.tokenizer("tiny-unigram");
    final String[] inputs = {
        "The quick brown fox jumps over the lazy dog.",
        "tokenization and segmentation",
        " Hello   world  ",
        "water running walked faster apple book work play"};
    final List<List<SubwordPiece>> expected = new ArrayList<>();
    for (final String input : inputs) {
      expected.add(tokenizer.encode(input));
    }

    final ExecutorService pool = Executors.newFixedThreadPool(8);
    try {
      final List<Future<Boolean>> futures = new ArrayList<>();
      for (int t = 0; t < 8; t++) {
        futures.add(pool.submit((Callable<Boolean>) () -> {
          for (int round = 0; round < 500; round++) {
            for (int i = 0; i < inputs.length; i++) {
              if (!expected.get(i).equals(tokenizer.encode(inputs[i]))) {
                return false;
              }
            }
          }
          return true;
        }));
      }
      for (final Future<Boolean> future : futures) {
        assertTrue(future.get(), "concurrent encoding must match single-threaded results");
      }
    } finally {
      pool.shutdownNow();
    }
  }

  @Test
  void testVocabularyAccessors() {
    final SentencePieceTokenizer tokenizer = SentencePieceFixtures.tokenizer("tiny-unigram");
    assertEquals(300, tokenizer.vocabularySize());
    assertEquals(SentencePieceTokenizer.Algorithm.UNIGRAM, tokenizer.algorithm());
    for (int id = 0; id < tokenizer.vocabularySize(); id++) {
      final String piece = tokenizer.idToPiece(id);
      if (!tokenizer.isUnknown(id) && !tokenizer.isControl(id)) {
        assertEquals(id, tokenizer.pieceToId(piece), "round trip of piece '" + piece + "'");
      }
    }
    assertEquals(tokenizer.unknownId(), tokenizer.pieceToId("definitely-not-in-the-vocabulary"));
    assertEquals("The id -1 is outside [0, 300).", assertThrows(IllegalArgumentException.class,
        () -> tokenizer.idToPiece(-1)).getMessage());
    assertEquals("The id 300 is outside [0, 300).", assertThrows(IllegalArgumentException.class,
        () -> tokenizer.idToPiece(tokenizer.vocabularySize())).getMessage());
    assertEquals("piece must not be null", assertThrows(IllegalArgumentException.class,
        () -> tokenizer.pieceToId(null)).getMessage());
  }

  @Test
  void testScoresAreFiniteAndRangeChecked() {
    final SentencePieceTokenizer tokenizer = SentencePieceFixtures.tokenizer("tiny-unigram");
    for (int id = 0; id < tokenizer.vocabularySize(); id++) {
      assertTrue(Float.isFinite(tokenizer.score(id)), "score of piece " + id);
    }
    assertEquals("The id -1 is outside [0, 300).", assertThrows(IllegalArgumentException.class,
        () -> tokenizer.score(-1)).getMessage());
    assertEquals("The id 300 is outside [0, 300).", assertThrows(IllegalArgumentException.class,
        () -> tokenizer.score(tokenizer.vocabularySize())).getMessage());
  }

  @Test
  void testBytePiecesExistOnlyInByteFallbackModels() {
    final SentencePieceTokenizer byteFallback =
        SentencePieceFixtures.tokenizer("tiny-unigram-bytefb");
    int bytePieces = 0;
    for (int id = 0; id < byteFallback.vocabularySize(); id++) {
      if (byteFallback.isByte(id)) {
        bytePieces++;
        assertTrue(byteFallback.idToPiece(id).startsWith("<0x"),
            "byte piece " + id + " is " + byteFallback.idToPiece(id));
      }
    }
    assertEquals(256, bytePieces, "byte fallback defines one piece per byte value");

    final SentencePieceTokenizer plain = SentencePieceFixtures.tokenizer("tiny-unigram");
    for (int id = 0; id < plain.vocabularySize(); id++) {
      assertFalse(plain.isByte(id), "piece " + id + " must not be a byte piece");
    }
    assertEquals("The id -1 is outside [0, 300).", assertThrows(IllegalArgumentException.class,
        () -> plain.isByte(-1)).getMessage());
  }

  @Test
  void testRejectsAPieceFieldThatCrossesItsMessageBoundary() {
    final byte[] model = {
        0x0A, 0x02,  // pieces sub-message with a two-byte payload
        0x0A, 0x04,  // piece string claiming four bytes outside that payload
        'a', 'b', 'c', 'd'};

    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> ModelProtoReader.read(model));

    assertEquals("The model data is malformed at byte 4: length 4 crosses its message boundary.",
        error.getMessage());
  }

  @Test
  void testRejectsMalformedUtf8InAPiece() {
    final byte[] model = {
        0x0A, 0x03,  // pieces sub-message
        0x0A, 0x01, (byte) 0xFF};

    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> ModelProtoReader.read(model));

    assertEquals("The model data is malformed at byte 4: string is not valid UTF-8.",
        error.getMessage());
  }

  /** Verifies that the tenth byte of a 64-bit varint cannot carry more than one value bit. */
  @Test
  void testRejectsVarintLargerThan64Bits() {
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    out.writeBytes(minimalModel(ModelProtoReader.RawModel.MODEL_TYPE_UNIGRAM));
    out.write(0x28); // Unknown field 5 with the varint wire type.
    for (int i = 0; i < 9; i++) {
      out.write(0x80);
    }
    out.write(0x02);

    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> ModelProtoReader.read(out.toByteArray()));

    assertEquals("The model data is malformed at byte 52: varint exceeds 64 bits.", error.getMessage());
  }

  /**
   * Verifies that a byte piece must be spelled as the reference writes it: {@code <0x}, two
   * ASCII digits or upper-case letters, then {@code >}. The reference refuses lower-case digits.
   */
  @ParameterizedTest
  @ValueSource(strings = {"<0x\uff26F>", "<0xff>", "<0xfF>", "<0XFF>", "<0xFFF>", "<0xF>"})
  void testRejectsBytePieceNotSpelledAsTheReferenceWritesIt(String piece) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> SentencePieceTokenizer.load(new ByteArrayInputStream(byteFallbackModel(piece))));

    assertEquals("The byte piece '" + piece + "' is invalid.", error.getMessage());
  }

  /**
   * Verifies that a piece type outside the six the format defines is refused rather than read
   * as some other type.
   *
   * @param type The piece type.
   */
  @ParameterizedTest
  @ValueSource(ints = {0, 7, 100, -1})
  void testRejectsUnknownPieceType(int type) {
    final ModelProtoBuilder model = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .piece("a", -1, type);

    final InvalidFormatException error = assertThrows(InvalidFormatException.class, model::load);

    assertEquals("The piece 'a' has the unknown type " + type + ".", error.getMessage());
  }

  /**
   * Verifies that a piece of 8000 or more bytes in UTF-8 is refused, as the reference refuses it,
   * whatever its length in UTF-16 units.
   *
   * @param codePoint The code point the piece repeats.
   * @param count     How often it repeats.
   * @param bytes     The UTF-8 length of the piece.
   */
  @ParameterizedTest
  @CsvSource({"120, 8000, 8000", "20013, 2667, 8001", "127829, 2000, 8000"})
  void testRejectsPieceOf8000BytesOrMore(int codePoint, int count, int bytes) {
    final ModelProtoBuilder model = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal(Character.toString(codePoint).repeat(count), -1);

    final InvalidFormatException error = assertThrows(InvalidFormatException.class, model::load);

    assertEquals("The piece with id 1 has " + bytes + " bytes in UTF-8; a piece must have fewer"
        + " than 8000.", error.getMessage());
  }

  /**
   * Verifies that the longest pieces the reference loads, 7999 bytes of ASCII and 7998 bytes of
   * three-byte characters, load.
   *
   * @param codePoint The code point the piece repeats.
   * @param count     How often it repeats.
   */
  @ParameterizedTest
  @CsvSource({"120, 7999", "20013, 2666"})
  void testLoadsPieceOfFewerThan8000Bytes(int codePoint, int count) throws IOException {
    final String piece = Character.toString(codePoint).repeat(count);
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal(piece, -1)
        .load();

    assertEquals(1, tokenizer.pieceToId(piece));
  }

  /**
   * Models whose pieces break a rule of the reference, each with the message the load fails
   * with.
   *
   * @return The model builders and messages.
   */
  static Stream<Arguments> invalidPieces() {
    return Stream.of(
        Arguments.of(withUnknown().normal("a", -1).normal("a", -2),
            "The piece 'a' is defined more than once."),
        Arguments.of(withUnknown().piece("<s>", 0, ModelProtoBuilder.CONTROL).normal("<s>", -1)
            .modelType(ModelProtoReader.RawModel.MODEL_TYPE_BPE),
            "The piece '<s>' is defined more than once."),
        Arguments.of(withUnknown().piece("<unk2>", 0, ModelProtoBuilder.UNKNOWN),
            "The model defines more than one unknown piece."),
        Arguments.of(withUnknown().piece("<0x41>", 0, ModelProtoBuilder.BYTE),
            "The model defines the byte piece '<0x41>' although byte fallback is disabled."),
        Arguments.of(withUnknown().piece("<0x00>", 0, ModelProtoBuilder.BYTE).byteFallback(),
            "The model enables byte fallback but defines no piece for byte 1."),
        Arguments.of(withUnknown().normal("a\0b", -1),
            "The piece with id 1 contains a null character."),
        Arguments.of(withUnknown().normal("", -1), "The model contains an empty piece at index 1."),
        Arguments.of(withUnknown().normal("a", Float.NaN), "The score of piece 'a' is not finite."),
        Arguments.of(withUnknown().normal("a", Float.POSITIVE_INFINITY),
            "The score of piece 'a' is not finite."),
        Arguments.of(withUnknown().normal("a", Float.NEGATIVE_INFINITY),
            "The score of piece 'a' is not finite."));
  }

  private static ModelProtoBuilder withUnknown() {
    return new ModelProtoBuilder().piece("<unk>", 0, ModelProtoBuilder.UNKNOWN);
  }

  @ParameterizedTest
  @MethodSource("invalidPieces")
  void testRejectsInvalidPieces(ModelProtoBuilder model, String message) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class, model::load);

    assertEquals(message, error.getMessage());
  }

  /**
   * Malformed protocol-buffer input, each with the message and byte position the parse fails
   * at.
   *
   * @param hex     The model bytes in hexadecimal.
   * @param message The expected message.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      // Field 1 (pieces) with the varint wire type.
      "0801 | The model data is malformed at byte 1: field 1 is not length-delimited.",
      // Field 0.
      "0200 | The model data is malformed at byte 1: invalid field number 0.",
      // Field 2^29, one past the largest field number.
      "8080808010 | The model data is malformed at byte 5: invalid field number 536870912.",
      // An unknown field 5 with the start-group wire type.
      "2b | The model data is malformed at byte 1: unsupported wire type 3.",
      // An unknown field 5 with a 64-bit value cut short.
      "2900 | The model data is malformed at byte 1: truncated field.",
      // A pieces tag without its length.
      "0a | The model data is malformed at byte 1: truncated varint.",
      // A pieces message of five bytes with three left.
      "0a05150000 | The model data is malformed at byte 2: length 5 crosses its message boundary.",
      // A score with the varint wire type.
      "0a021001 | The model data is malformed at byte 3: field 2 is not a 32-bit value.",
      // A score cut short inside its piece message.
      "0a03150000 | The model data is malformed at byte 3: truncated 32-bit value.",
      // A piece type with the length-delimited wire type.
      "0a021a00 | The model data is malformed at byte 3: field 3 is not a varint."})
  void testRejectsMalformedProtocolBuffer(String hex, String message) {
    final byte[] model = HexFormat.of().parseHex(hex);

    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> ModelProtoReader.read(model));

    assertEquals(message, error.getMessage());
  }

  /**
   * Character maps whose layout is broken, each with the message the load fails with.
   *
   * @return The serialized maps and messages.
   */
  static Stream<Arguments> malformedCharsMaps() {
    final byte[] trieOfEightBytes = new byte[4 + 8 + 1];
    trieOfEightBytes[0] = 8;
    final byte[] trieWithoutReplacements = new byte[4 + 1024];
    trieWithoutReplacements[1] = 4;
    final int[] keyless = new int[256];
    keyless[0] = 1 << 10;
    return Stream.of(
        Arguments.of(trieOfEightBytes,
            "The precompiled character map trie size 8 is not a positive multiple of 1024."),
        Arguments.of(new byte[] {0, 0, 0, 0, 0},
            "The precompiled character map trie size 0 is not a positive multiple of 1024."),
        Arguments.of(trieWithoutReplacements, "The precompiled character map declares a trie of"
            + " 1024 bytes but only 1024 bytes follow."),
        Arguments.of(ModelProtoBuilder.charsMap(keyless, new byte[] {'x'}),
            "The precompiled character map replacement block is not null-terminated."));
  }

  @ParameterizedTest
  @MethodSource("malformedCharsMaps")
  void testRejectsMalformedCharsMap(byte[] charsMap, String message) {
    final ModelProtoBuilder model = withUnknown().normal("a", -1).charsMap(charsMap);

    final InvalidFormatException error = assertThrows(InvalidFormatException.class, model::load);

    assertEquals(message, error.getMessage());
  }

  /**
   * Builds a byte-fallback model, replacing the {@code <0xFF>} piece with the supplied text.
   *
   * @param lastBytePiece The text of the piece assigned to byte {@code 0xFF}.
   * @return The encoded model.
   */
  private byte[] byteFallbackModel(String lastBytePiece) {
    return new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .bytePieces(255, lastBytePiece)
        .byteFallback()
        .build();
  }

  private byte[] readModel() throws IOException {
    try (InputStream in =
             SentencePieceModelValidationTest.class.getResourceAsStream("tiny-unigram.model")) {
      return in.readAllBytes();
    }
  }

  // A minimal model: three reserved pieces (<unk>, <s>, </s>), one normal piece and a trainer
  // spec with the requested model type.
  private byte[] minimalModel(int modelType) {
    return new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .piece("<s>", 0, ModelProtoBuilder.CONTROL)
        .piece("</s>", 0, ModelProtoBuilder.CONTROL)
        .normal("a", 0)
        .modelType(modelType)
        .build();
  }

  private byte[] minimalModelWithoutUnk() {
    return new ModelProtoBuilder().normal("a", 0).normal("b", 0).build();
  }
}
