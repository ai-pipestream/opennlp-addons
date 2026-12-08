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

package opennlp.embeddings.annotator;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.embeddings.annotator.EmbeddingAnnotatorTestSupport.RecordingEmbedder;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.util.Span;

/** Tests the source-key check, per-document batching, and concurrent use. */
public class EmbeddingAnnotatorTest {

  /** Embeds text as its length and first character code, enough to observe alignment. */
  private static final TextEmbedder FIXTURE = new TextEmbedder() {
    /** {@inheritDoc} */
    @Override
    public float[] embed(CharSequence text) {
      return new float[] {text.length(), text.isEmpty() ? 0 : text.charAt(0)};
    }

    /** {@inheritDoc} */
    @Override
    public int dimension() {
      return 2;
    }
  };

  /** Document-scoped layers have no spans and cannot supply covered text. */
  @Test
  void testDocumentScopedSourceLayerIsRejected() {
    final LayerKey<String> language = Layers.documentKey("language", String.class);
    final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
        () -> new EmbeddingAnnotator(FIXTURE, language));
    Assertions.assertEquals("source must be a positional layer: opennlp:language<String>",
        e.getMessage());
  }

  /**
   * Concurrent calls with a stateless embedder match sequential results.
   *
   * @throws Exception Thrown if a worker fails or does not finish in time.
   */
  @Test
  void testConcurrentAnnotationYieldsIdenticalResults() throws Exception {
    final Document docA = Document.of("Dogs bark.").with(Layers.TOKENS, List.of(
        new Annotation<>(new Span(0, 4), "Dogs"),
        new Annotation<>(new Span(5, 9), "bark"),
        new Annotation<>(new Span(9, 10), ".")));
    final Document docB = Document.of("Cats nap.").with(Layers.TOKENS, List.of(
        new Annotation<>(new Span(0, 4), "Cats"),
        new Annotation<>(new Span(5, 8), "nap"),
        new Annotation<>(new Span(8, 9), ".")));
    final EmbeddingAnnotator annotator = new EmbeddingAnnotator(FIXTURE, Layers.TOKENS);
    final List<Annotation<float[]>> expectedA = annotator.annotate(docA).get(annotator.layer());
    final List<Annotation<float[]>> expectedB = annotator.annotate(docB).get(annotator.layer());

    final int threads = 8;
    final ExecutorService pool = Executors.newFixedThreadPool(threads);
    try {
      final CountDownLatch start = new CountDownLatch(1);
      final List<Future<?>> workers = new ArrayList<>(threads);
      for (int t = 0; t < threads; t++) {
        final Document input = t % 2 == 0 ? docA : docB;
        final List<Annotation<float[]>> expected = t % 2 == 0 ? expectedA : expectedB;
        workers.add(pool.submit(() -> {
          start.await();
          for (int round = 0; round < 50; round++) {
            final List<Annotation<float[]>> actual =
                annotator.annotate(input).get(annotator.layer());
            Assertions.assertEquals(expected.size(), actual.size());
            for (int i = 0; i < expected.size(); i++) {
              Assertions.assertEquals(expected.get(i).span(), actual.get(i).span());
              Assertions.assertArrayEquals(expected.get(i).value(), actual.get(i).value());
            }
          }
          return null;
        }));
      }
      start.countDown();
      for (final Future<?> worker : workers) {
        worker.get(30, TimeUnit.SECONDS);
      }
    } finally {
      pool.shutdownNow();
    }
  }

  /** One batch embeds distinct texts; repeated texts share a vector on separate spans. */
  @Test
  void testDistinctCoveredTextsEmbedInOneBatch() {
    final Document base = Document.of("Dogs chase Dogs").with(Layers.TOKENS, List.of(
        new Annotation<>(new Span(0, 4), "Dogs"),
        new Annotation<>(new Span(5, 10), "chase"),
        new Annotation<>(new Span(11, 15), "Dogs")));
    final RecordingEmbedder embedder = new RecordingEmbedder();
    final EmbeddingAnnotator annotator = new EmbeddingAnnotator(embedder, Layers.TOKENS);
    final List<Annotation<float[]>> vectors = annotator.annotate(base).get(annotator.layer());

    Assertions.assertEquals(1, embedder.batchCalls);
    Assertions.assertEquals(0, embedder.singleCalls);
    Assertions.assertEquals(List.of("Dogs", "chase"), embedder.seen);

    Assertions.assertEquals(3, vectors.size());
    Assertions.assertEquals(new Span(0, 4), vectors.get(0).span());
    Assertions.assertEquals(new Span(5, 10), vectors.get(1).span());
    Assertions.assertEquals(new Span(11, 15), vectors.get(2).span());
    Assertions.assertArrayEquals(new float[] {0, 4}, vectors.get(0).value());
    Assertions.assertArrayEquals(new float[] {1, 5}, vectors.get(1).value());
    Assertions.assertSame(vectors.get(0).value(), vectors.get(2).value());
  }
}
