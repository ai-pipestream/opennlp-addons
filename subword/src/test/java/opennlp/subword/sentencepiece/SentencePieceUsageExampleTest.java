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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.tokenize.SubwordPiece;
import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the code examples of the SentencePiece chapter of the manual and checks what the chapter
 * says about their results. The bundled test models stand in for the files the examples load:
 * {@code tiny-unigram} for {@code spiece.model} and {@code tiny-unigram-bytefb} for
 * {@code byte-fallback.model}. Their outputs equal those of the reference library.
 */
class SentencePieceUsageExampleTest {

  @TempDir
  Path dir;

  private Path modelFile;
  private Path byteFallbackFile;

  @BeforeEach
  void copyModels() throws IOException {
    modelFile = copy("tiny-unigram", "spiece.model");
    byteFallbackFile = copy("tiny-unigram-bytefb", "byte-fallback.model");
  }

  private Path copy(String model, String fileName) throws IOException {
    final Path target = dir.resolve(fileName);
    try (InputStream in = SentencePieceUsageExampleTest.class
        .getResourceAsStream(model + SentencePieceFixtures.MODEL_SUFFIX)) {
      assertNotNull(in, "missing test resource " + model + SentencePieceFixtures.MODEL_SUFFIX);
      Files.copy(in, target);
    }
    return target;
  }

  /** The usage example: load a model, encode text with spans, and encode it to ids. */
  @Test
  void testLoadEncodeAndEncodeToIds() throws IOException {
    final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(modelFile);

    final List<String> lines = new ArrayList<>();
    for (SubwordPiece piece : tokenizer.encode("Subword pieces keep their original offsets.")) {
      lines.add(piece.piece() + " -> id " + piece.id()
          + ", original text [" + piece.start() + ", " + piece.end() + ")");
    }

    final int[] ids = tokenizer.encodeToIds("Ready for the embedding layer.");

    // The first lines the chapter shows.
    assertEquals(List.of(
        "▁ -> id 5, original text [0, 0)",
        "S -> id 297, original text [0, 1)",
        "u -> id 19, original text [1, 2)",
        "b -> id 35, original text [2, 3)",
        "word -> id 117, original text [3, 7)",
        "▁piece -> id 68, original text [7, 13)"), lines.subList(0, 6));
    assertEquals(20, lines.size());
    assertArrayEquals(new int[] {5, 227, 8, 11, 27, 25, 134, 16, 10, 5, 8, 21, 35, 17, 27, 28,
        218, 25, 14, 7}, ids);
  }

  /** The vocabulary example: look up pieces, ids and scores. */
  @Test
  void testInspectTheVocabulary() throws IOException {
    final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(modelFile);

    int id = tokenizer.pieceToId("\u2581the");
    String piece = tokenizer.idToPiece(id);
    float score = tokenizer.score(id);
    boolean unknown = tokenizer.isUnknown(tokenizer.pieceToId("no such piece"));

    assertEquals(10, id);
    assertEquals("▁the", piece);
    assertEquals(-4.0586395f, score);
    assertTrue(unknown);
    assertEquals(300, tokenizer.vocabularySize());
    assertEquals(SentencePieceTokenizer.Algorithm.UNIGRAM, tokenizer.algorithm());
    assertEquals(0, tokenizer.unknownId());
    assertTrue(tokenizer.isControl(tokenizer.pieceToId("<s>")));
  }

  /**
   * The byte fallback example: a character the vocabulary does not cover becomes the pieces of
   * its UTF-8 bytes, and the last of them spans the character.
   */
  @Test
  void testByteFallback() throws IOException {
    final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(byteFallbackFile);

    final List<SubwordPiece> pieces = tokenizer.encode("naïve");

    assertEquals(List.of(
        new SubwordPiece("▁na", 505, 0, 2),
        new SubwordPiece("<0xC3>", 200, 2, 2),
        new SubwordPiece("<0xAF>", 180, 2, 3),
        new SubwordPiece("ve", 331, 3, 5)), pieces);
    assertTrue(tokenizer.isByte(200));
  }

  /** The normalization example: map a span of the normalized text back to the source. */
  @Test
  void testNormalizeAligned() throws IOException {
    final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(modelFile);

    AlignedText aligned = tokenizer.normalizeAligned("\uFB01nancial café");
    String normalized = aligned.normalizedString();
    Span ligature = aligned.toOriginalSpan(1, 3);

    assertEquals("▁financial▁café", normalized);
    assertEquals(new Span(0, 1), ligature);
    assertEquals(normalized, tokenizer.normalize("\uFB01nancial café").toString());
  }

  /** The serialization example: write a tokenizer and read it back with higher limits. */
  @Test
  void testSerializeAndDeserialize() throws IOException, ClassNotFoundException {
    final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(modelFile);

    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    tokenizer.serialize(bytes);
    SentencePieceTokenizer copy = SentencePieceTokenizer.deserialize(
        new ByteArrayInputStream(bytes.toByteArray()),
        new SentencePieceTokenizer.DeserializationLimits(64, 10_000_000, 20_000_000));

    final String text = "Subword pieces keep their original offsets.";
    assertEquals(tokenizer.encode(text), copy.encode(text));
    assertEquals(new SentencePieceTokenizer.DeserializationLimits(64, 5_000_000, 10_000_000),
        SentencePieceTokenizer.DeserializationLimits.DEFAULT);
  }
}
