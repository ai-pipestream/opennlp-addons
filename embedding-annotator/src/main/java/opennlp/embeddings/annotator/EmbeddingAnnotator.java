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
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.embeddings.EmbeddingException;
import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * Embeds the covered text of each annotation of a source layer through a
 * {@link TextEmbedder} and adds a layer of {@code float[]} vectors on the same spans.
 *
 * <p>The provided layer's identifier is the source layer's identifier prefixed with
 * {@code "embeddings:"}, for example {@code embeddings:opennlp:tokens} for a source
 * layer with the identifier {@code opennlp:tokens}. Token and sentence embeddings can
 * coexist under distinct keys. Two annotators over the same source provide the same key,
 * so they cannot both add their output to one document. Read the output through
 * {@link #layer()}.</p>
 *
 * <p>The embedder receives the covered text of each source annotation, taken from
 * {@link Document#text()} by the annotation's span; the annotation's stored value is
 * never consulted. Spans count UTF-16 units and the covered text is passed unchanged: an
 * empty or whitespace-only span is embedded like any other text, and a span that splits a
 * surrogate pair passes a lone surrogate. What such a text embeds to is up to the
 * embedder. Every source annotation gets a vector, so the provided layer has the size and
 * order of the source layer. The source layer must be positional and present. An empty
 * source layer produces an empty vector layer without calling the embedder.</p>
 *
 * <p>For each nonempty source layer, one {@link TextEmbedder#embedAll(List)} call embeds
 * the distinct covered texts in first-appearance order. Texts are compared exactly,
 * without case folding or Unicode normalization, and only within one document. The batch
 * must contain one non-null vector per distinct text, each of length
 * {@link TextEmbedder#dimension()}. No resizing, pooling, normalization, or component
 * filtering is applied.</p>
 *
 * <p>Arrays are stored without copying, and equal texts share one array. Callers and
 * embedders must treat the arrays as read-only; clone a vector before changing it.</p>
 *
 * <p>The caller owns the embedder: the annotator never closes it. Instances are immutable
 * and keep no per-document state, so one instance may serve concurrent calls, which the
 * {@link TextEmbedder} contract requires every embedder to allow.</p>
 *
 * @since 3.0.0
 */
public class EmbeddingAnnotator implements DocumentAnnotator {

  private final TextEmbedder embedder;
  private final LayerKey<String> source;
  private final LayerKey<float[]> layer;

  /**
   * Initializes the annotator and derives the provided layer from the source layer by
   * prefixing the source layer's identifier with {@code "embeddings:"}.
   *
   * @param embedder The embedder to delegate to. Must not be {@code null}.
   * @param source The layer whose annotations are embedded, for example the token or
   *               sentence layer. Must not be {@code null} and must be
   *               {@link LayerKey.Scope#POSITIONAL positional}, because every annotation
   *               is embedded by its span.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null} or if
   *         {@code source} is not positional.
   */
  public EmbeddingAnnotator(TextEmbedder embedder, LayerKey<String> source) {
    ParamChecks.requireNonNullArg(embedder, "embedder");
    ParamChecks.requireNonNullArg(source, "source");
    if (source.scope() != LayerKey.Scope.POSITIONAL) {
      throw new IllegalArgumentException("source must be a positional layer: " + source);
    }
    this.embedder = embedder;
    this.source = source;
    this.layer = LayerKey.of("embeddings:" + source.id(), float[].class);
  }

  /**
   * @return The layer this instance provides: one vector per source annotation, on the
   *         source annotation's span. The layer's identifier is the source layer's
   *         identifier prefixed with {@code "embeddings:"}. Never {@code null}.
   */
  public LayerKey<float[]> layer() {
    return layer;
  }

  /**
   * {@inheritDoc}
   *
   * <p>Adds the vectors under {@link #layer()} after validating the embedding batch.
   * Exceptions thrown by the embedder reach the caller unchanged.</p>
   *
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null}, lacks the
   *         source layer, or already has the output layer, or if the embedder returns a
   *         null batch, an incorrect number of vectors, a null vector, or a vector whose
   *         length differs from its declared dimension.
   * @throws EmbeddingException Thrown if the embedder fails to embed the covered texts.
   * @throws IllegalStateException Thrown if the embedder is closed.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, source);
    if (document.layers().contains(layer)) {
      throw new IllegalArgumentException("layer is already present: " + layer);
    }
    final CharSequence text = document.text();
    final List<Annotation<String>> annotations = document.get(source);
    if (annotations.isEmpty()) {
      return document.with(layer, List.of());
    }
    // Map source annotations to the first occurrence of their covered text.
    final Map<String, Integer> distinctIndex = new HashMap<>();
    final List<String> distinct = new ArrayList<>();
    final int[] route = new int[annotations.size()];
    for (int i = 0; i < annotations.size(); i++) {
      final Span span = annotations.get(i).span();
      final String covered = text.subSequence(span.getStart(), span.getEnd()).toString();
      final Integer seen = distinctIndex.putIfAbsent(covered, distinct.size());
      if (seen == null) {
        distinct.add(covered);
        route[i] = distinct.size() - 1;
      } else {
        route[i] = seen;
      }
    }
    final float[][] embedded = embedder.embedAll(distinct);
    if (embedded == null) {
      throw new IllegalArgumentException("embedder returned a null batch");
    }
    if (embedded.length != distinct.size()) {
      throw new IllegalArgumentException("embedder returned " + embedded.length
          + " vectors for " + distinct.size() + " texts; embedAll must return one vector "
          + "per input, in input order");
    }
    final int dimension = embedder.dimension();
    for (int i = 0; i < embedded.length; i++) {
      if (embedded[i] == null) {
        throw new IllegalArgumentException("embedder returned a null vector at batch index " + i);
      }
      if (embedded[i].length != dimension) {
        throw new IllegalArgumentException("embedder returned a vector of dimension "
            + embedded[i].length + " at batch index " + i + "; expected " + dimension);
      }
    }
    final List<Annotation<float[]>> vectors = new ArrayList<>(annotations.size());
    for (int i = 0; i < annotations.size(); i++) {
      vectors.add(new Annotation<>(annotations.get(i).span(), embedded[route[i]]));
    }
    return document.with(layer, vectors);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The single-element set holding the source layer given at construction.</p>
   */
  @Override
  public Set<LayerKey<?>> requires() {
    return Set.of(source);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The single-element set holding {@link #layer()}.</p>
   */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(layer);
  }

  /**
   * {@return the annotator's simple class name, which names it in pipeline validation
   * messages}
   */
  @Override
  public String toString() {
    return getClass().getSimpleName();
  }
}
