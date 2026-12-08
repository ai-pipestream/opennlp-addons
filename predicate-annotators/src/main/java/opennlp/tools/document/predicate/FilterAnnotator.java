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

package opennlp.tools.document.predicate;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.BiPredicate;
import java.util.function.Predicate;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.util.ParamChecks;

/**
 * Writes the annotations of one layer that pass a predicate to a second layer of the same
 * scope. A predicate may inspect an annotation, or both the annotation and its document.
 * The target layer holds the passing annotation instances in source order, and the source
 * layer is unchanged. An empty source layer, or one in which no annotation passes, yields
 * an empty target layer.
 *
 * <p>The filter requires its source layer. A predicate that reads other layers declares
 * them with {@link #requiring(LayerKey...)}, so a pipeline orders their producers first
 * and a document without one of them is rejected before the predicate runs. An exception
 * thrown by the predicate reaches the caller unchanged.</p>
 *
 * <p>This annotator is immutable and safe for concurrent use when its predicate is.</p>
 *
 * @param <T> The value type of the filtered layer.
 *
 * @since 3.0.0
 */
public final class FilterAnnotator<T> implements DocumentAnnotator {

  private final LayerKey<T> source;
  private final LayerKey<T> target;
  private final BiPredicate<Document, Annotation<T>> keep;
  private final Set<LayerKey<?>> required;
  private final LayerKey<?>[] requiredLayers;

  /**
   * Creates a filter with a predicate that inspects each annotation.
   *
   * @param source The layer to read. Must not be {@code null}.
   * @param target The layer to write matching annotations to. Must not be {@code null},
   *               must differ from {@code source}, because a document rejects a
   *               duplicate layer, and must have the {@link LayerKey#scope() scope} of
   *               {@code source}, because the annotations are copied with their spans.
   * @param keep The predicate an annotation must pass. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}, the two
   *         layers are equal, or their scopes differ.
   */
  public FilterAnnotator(LayerKey<T> source, LayerKey<T> target,
      Predicate<Annotation<T>> keep) {
    this(source, target, documentAware(keep));
  }

  /**
   * Creates a filter with a predicate that can inspect the document and each annotation.
   *
   * @param source The layer to read. Must not be {@code null}.
   * @param target The layer to write matching annotations to. Must not be {@code null},
   *               must differ from {@code source}, and must have the
   *               {@link LayerKey#scope() scope} of {@code source}.
   * @param keep The predicate an annotation must pass. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}, the two
   *         layers are equal, or their scopes differ.
   */
  public FilterAnnotator(LayerKey<T> source, LayerKey<T> target,
      BiPredicate<Document, Annotation<T>> keep) {
    ParamChecks.requireNonNullArg(source, "source");
    ParamChecks.requireNonNullArg(target, "target");
    if (source.equals(target)) {
      throw new IllegalArgumentException("target must differ from source");
    }
    if (source.scope() != target.scope()) {
      throw new IllegalArgumentException("target must have the same scope as source");
    }
    ParamChecks.requireNonNullArg(keep, "keep");
    this.source = source;
    this.target = target;
    this.keep = keep;
    this.required = Set.of(source);
    this.requiredLayers = new LayerKey<?>[] {source};
  }

  /**
   * Creates a filter that copies a validated filter and requires the given layers.
   *
   * @param filter The filter to copy.
   * @param required The layers to require, the source first.
   */
  private FilterAnnotator(FilterAnnotator<T> filter, Set<LayerKey<?>> required) {
    this.source = filter.source;
    this.target = filter.target;
    this.keep = filter.keep;
    this.required = required;
    this.requiredLayers = required.toArray(LayerKey<?>[]::new);
  }

  /**
   * Returns a filter that also requires the layers its predicate reads, so a pipeline
   * sees the dependency and a document without one of them is rejected before the
   * predicate runs.
   *
   * @param layers The layers the predicate reads besides the source. Must not be
   *               {@code null}, contain {@code null}, or contain the target layer.
   * @return A new filter with the same layers and predicate. Never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code layers} is {@code null}, contains
   *         {@code null}, or contains the target layer.
   */
  public FilterAnnotator<T> requiring(LayerKey<?>... layers) {
    return new FilterAnnotator<>(this, PredicateLayers.union(required, provides(), layers));
  }

  /**
   * Adapts the annotation-only constructor argument.
   *
   * @param keep The annotation filter.
   * @param <T> The annotation value type.
   * @return A filter that ignores the document argument.
   * @throws IllegalArgumentException Thrown if {@code keep} is {@code null}.
   */
  private static <T> BiPredicate<Document, Annotation<T>> documentAware(
      Predicate<Annotation<T>> keep) {
    ParamChecks.requireNonNullArg(keep, "keep");
    return (document, annotation) -> keep.test(annotation);
  }

  /**
   * {@inheritDoc}
   *
   * Adds the target layer with matching source annotations in source order.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, requiredLayers);
    final List<Annotation<T>> matches = new ArrayList<>();
    for (final Annotation<T> annotation : document.get(source)) {
      if (keep.test(document, annotation)) {
        matches.add(annotation);
      }
    }
    return document.with(target, matches);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return required;
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(target);
  }

  /**
   * {@return the class name with the source and target layers, for example
   * {@code FilterAnnotator[source=opennlp:entities<String>, target=persons<String>]},
   * which names the filter in pipeline validation messages}
   */
  @Override
  public String toString() {
    return getClass().getSimpleName() + "[source=" + source + ", target=" + target + "]";
  }
}
