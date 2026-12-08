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

package opennlp.tools.extraction;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

import opennlp.tools.commons.Internal;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.LayerKey;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * The output layer of an annotator that adds one annotation per extracted mention, with
 * the checks a provider's mentions pass before they become annotations.
 *
 * <p>A mention list must not be {@code null} or hold {@code null}, and its spans must lie
 * within the text, in text order, without overlapping; adjacent and zero-width spans are
 * valid. Each annotation covers the span of its mention.</p>
 *
 * @param <T> The mention type.
 * @since 3.0.0
 */
@Internal
public final class MentionLayer<T> {

  private final LayerKey<T> key;
  private final Function<T, Span> spanOf;

  /**
   * Initializes the layer.
   *
   * @param key The key the annotations are added under. Must not be {@code null}.
   * @param spanOf Reads the span of a mention. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}.
   */
  public MentionLayer(LayerKey<T> key, Function<T, Span> spanOf) {
    ParamChecks.requireNonNullArg(key, "key");
    ParamChecks.requireNonNullArg(spanOf, "spanOf");
    this.key = key;
    this.spanOf = spanOf;
  }

  /**
   * Checks that a document does not hold the layer yet, before an annotator does any
   * work for it.
   *
   * @param document The document to annotate. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null} or
   *         already holds the layer.
   */
  public void requireAbsent(Document document) {
    ParamChecks.requireNonNullArg(document, "document");
    if (document.layers().contains(key)) {
      throw new IllegalArgumentException("layer is already present: " + key);
    }
  }

  /**
   * Checks the mentions a provider returned.
   *
   * @param mentions The provider result.
   * @param textLength The document length in UTF-16 code units.
   * @return {@code mentions}, neither copied nor reordered.
   * @throws IllegalArgumentException Thrown if the result is {@code null}, holds
   *         {@code null}, or has spans beyond the text, out of order, or overlapping.
   */
  public List<T> checked(List<T> mentions, int textLength) {
    if (mentions == null) {
      throw new IllegalArgumentException("extractor returned a null result");
    }
    int previousEnd = 0;
    for (final T mention : mentions) {
      if (mention == null) {
        throw new IllegalArgumentException("extractor returned a null mention");
      }
      final Span span = spanOf.apply(mention);
      if (span.getEnd() > textLength) {
        throw new IllegalArgumentException("extractor returned a span beyond the text: " + span);
      }
      if (span.getStart() < previousEnd) {
        throw new IllegalArgumentException(
            "extractor returned an unordered or overlapping span: " + span);
      }
      previousEnd = span.getEnd();
    }
    return mentions;
  }

  /**
   * Adds the layer with one annotation per mention.
   *
   * @param document The document to annotate. Must not be {@code null}.
   * @param mentions The mentions, as {@link #checked(List, int)} accepts them.
   * @return A new document with the layer added. Never {@code null}.
   * @throws IllegalArgumentException Thrown if the document rejects the layer.
   */
  public Document with(Document document, List<T> mentions) {
    final List<Annotation<T>> annotations = new ArrayList<>(mentions.size());
    for (final T mention : mentions) {
      annotations.add(new Annotation<>(spanOf.apply(mention), mention));
    }
    return document.with(key, annotations);
  }
}
