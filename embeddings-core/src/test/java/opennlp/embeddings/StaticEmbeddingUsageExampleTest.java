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
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.embeddings.TextEmbedderProvider;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the code examples of the static embeddings chapter of the manual: loading, embedding,
 * similarity, nearest-neighbor search, analogies, the explicit overloads, the token limit and
 * the provider lookup. The model directories are the small tables of
 * {@link EmbeddingTestFixtures}.
 */
public class StaticEmbeddingUsageExampleTest {

  @Test
  void testEmbedSimilarityNeighborsAndAnalogy(@TempDir Path dir) throws IOException {
    EmbeddingTestFixtures.writeAnalogyDirectory(dir);

    StaticEmbeddingModel model = StaticEmbeddingModel.load(dir);

    float[] vector = model.embed("king");
    double similarity = model.similarity("king", "queen");
    List<Neighbor> neighbors = model.mostSimilar("king", 3);
    List<Neighbor> analogy = model.analogy("man", "king", "woman", 1);

    // The table holds king = [3, 3] and queen = [2, 4] and does not normalize.
    assertArrayEquals(new float[] {3f, 3f}, vector);
    // cos = 18 / sqrt(18 * 20) = 3 / sqrt(10)
    assertEquals(0.9486832980505138, similarity, 1e-12);
    // man and woman score as queen does; equal scores keep the row order.
    assertEquals(List.of("king", "queen", "man"),
        neighbors.stream().map(Neighbor::token).toList());
    // king - man + woman = [3, 3] - [2, 1] + [1, 2] = [2, 4], which is queen.
    assertEquals(1, analogy.size());
    assertEquals("queen", analogy.get(0).token());
    assertEquals(1.0, analogy.get(0).similarity(), 1e-12);
  }

  @Test
  void testExplicitOverloads(@TempDir Path wordPieceDir, @TempDir Path sentencePieceDir)
      throws IOException {
    EmbeddingTestFixtures.writeAnalogyDirectory(wordPieceDir);
    EmbeddingTestFixtures.writeSentencePieceDirectory(sentencePieceDir);

    // The manual's explicit WordPiece overload: the data files plus the two switches the
    // model's configuration publishes.
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(
        wordPieceDir.resolve("vocab.txt"), wordPieceDir.resolve("model.safetensors"),
        StaticEmbeddingModel.Casing.UNCASED,
        StaticEmbeddingModel.Normalization.L2);
    assertEquals(2, model.dimension());
    assertUnitLength(model.embed("king"));

    // The manual's explicit SentencePiece overload: no casing switch, because the trained
    // .model file carries the model's own text normalizer.
    final StaticEmbeddingModel multilingual = StaticEmbeddingModel.loadSentencePiece(
        sentencePieceDir.resolve("sentencepiece.bpe.model"),
        sentencePieceDir.resolve("tokenizer.json"),
        sentencePieceDir.resolve("model.safetensors"),
        StaticEmbeddingModel.Normalization.L2);
    assertEquals(EmbeddingTestFixtures.SENTENCEPIECE_DIMENSION, multilingual.dimension());
    assertUnitLength(multilingual.embed("a"));
  }

  @Test
  void testWithMaxTokens(@TempDir Path dir) throws IOException {
    EmbeddingTestFixtures.writeAnalogyDirectory(dir);

    StaticEmbeddingModel model = StaticEmbeddingModel.load(
        dir.resolve("vocab.txt"), dir.resolve("model.safetensors"),
        StaticEmbeddingModel.Casing.UNCASED,
        StaticEmbeddingModel.Normalization.L2);
    StaticEmbeddingModel limited = model.withMaxTokens(256);

    assertEquals(512, model.maxTokens());
    assertEquals(256, limited.maxTokens());
    assertArrayEquals(model.embed("king queen"), limited.embed("king queen"));
  }

  @Test
  void testProviderLookup(@TempDir Path dir) throws IOException {
    EmbeddingTestFixtures.writeAnalogyDirectory(dir);
    float[] vector;

    ProviderSpec spec = ProviderSpec.of(dir, Map.of());
    try (TextEmbedder embedder =
             Providers.of(TextEmbedderProvider.class).select(spec).create(spec)) {
      vector = embedder.embed("king");
    }

    assertArrayEquals(new float[] {3f, 3f}, vector);
  }

  /**
   * Asserts that a vector has unit L2 length, the visible effect of choosing
   * {@code Normalization.L2} in the explicit overloads.
   *
   * @param vector The vector to measure.
   */
  private void assertUnitLength(float[] vector) {
    double normSquared = 0;
    for (final float v : vector) {
      normSquared += (double) v * v;
    }
    assertEquals(1.0, Math.sqrt(normSquared), 1e-5);
  }
}
