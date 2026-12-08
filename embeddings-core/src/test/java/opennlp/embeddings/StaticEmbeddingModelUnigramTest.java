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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The self-contained Model2Vec Unigram layout: a {@code tokenizer.json} that carries the
 * vocabulary, scores, normalizer and pre-tokenizer, a {@code config.json}, and the table. No
 * trained SentencePiece {@code .model} file is present.
 *
 * <p>The vocabulary below segments {@code "a b"} as {@code ▁ a ▁b}: the word-boundary marker
 * before {@code a} is a piece of its own, because the vocabulary has no {@code ▁a}. The
 * five-letter pieces only raise the median piece length, so the code point cut that precedes
 * tokenizing keeps every test text whole.</p>
 */
class StaticEmbeddingModelUnigramTest {

  private static final String TOKENIZER_JSON = "{"
      + "\"normalizer\":{\"type\":\"Precompiled\",\"precompiled_charsmap\":\"\"},"
      + "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"▁\","
      + "\"prepend_scheme\":\"always\",\"split\":false},"
      + "\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"byte_fallback\":false,\"vocab\":["
      + "[\"<unk>\",0.0],[\"▁\",-2.0],[\"a\",-1.0],[\"b\",-1.0],[\"▁b\",-0.5],"
      + "[\"vvvvv\",-9.0],[\"wwwww\",-9.0],[\"xxxxx\",-9.0],[\"yyyyy\",-9.0]]}}";

  /** The table rows in vocabulary order; the unknown row is never pooled. */
  private static final float[][] ROWS = {
      {9f, 9f},  // <unk>
      {1f, 0f},  // ▁
      {0f, 1f},  // a
      {2f, 2f},  // b
      {0f, 3f},  // ▁b
      {5f, 5f}, {5f, 5f}, {5f, 5f}, {5f, 5f}
  };

  /**
   * Writes the model directory with the given {@code config.json} body and loads it.
   *
   * @param dir    The directory to write into.
   * @param config The {@code config.json} content.
   * @return The loaded model.
   * @throws IOException Thrown if writing or loading fails.
   */
  private StaticEmbeddingModel load(Path dir, String config) throws IOException {
    Files.writeString(dir.resolve("tokenizer.json"), TOKENIZER_JSON);
    Files.writeString(dir.resolve("config.json"), config);
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", ROWS));
    return StaticEmbeddingModel.load(dir);
  }

  @Test
  void testLoadsAndPoolsTheSegmentedPieces(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = load(dir, "{\"normalize\":false}");

    assertEquals(9, model.vocabularySize());
    assertEquals(2, model.dimension());
    // "a b" is ▁ a ▁b: ([1,0] + [0,1] + [0,3]) / 3.
    assertArrayEquals(new float[] {1f / 3f, 4f / 3f}, model.embed("a b"), 1e-6f);
  }

  @Test
  void testDropsTheUnknownPiece(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model = load(dir, "{\"normalize\":false}");

    // "a €" is ▁ a ▁ <unk>; the unknown piece is dropped, as for WordPiece:
    // ([1,0] + [0,1] + [1,0]) / 3.
    assertArrayEquals(new float[] {2f / 3f, 1f / 3f}, model.embed("a €"), 1e-6f);
  }

  @Test
  void testTheWordBoundaryMarkerCountsTowardTheMaxLength(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        load(dir, "{\"normalize\":false,\"max_length\":2}");

    // "a a a" is ▁ a ▁ a ▁ a. The first marker covers no character of the text, yet it is a
    // token: the first two tokens are ▁ and a, ([1,0] + [0,1]) / 2.
    assertArrayEquals(new float[] {0.5f, 0.5f}, model.embed("a a a"), 1e-6f);
  }

  @Test
  void testUnknownPiecesCountTowardTheMaxLength(@TempDir Path dir) throws IOException {
    final StaticEmbeddingModel model =
        load(dir, "{\"normalize\":false,\"max_length\":2}");

    // "€ b" is ▁ <unk> ▁b; the limit keeps ▁ and <unk>, and the unknown piece is dropped.
    assertArrayEquals(new float[] {1f, 0f}, model.embed("€ b"), 1e-6f);
  }
}
