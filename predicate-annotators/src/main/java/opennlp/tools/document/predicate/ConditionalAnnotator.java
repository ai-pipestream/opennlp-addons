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

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Predicate;

import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.util.ParamChecks;

/**
 * Chooses an annotator according to a condition over the document. The two-argument
 * form adds the true branch's provided layers empty when the condition does not hold.
 * The three-argument form runs an explicit false branch with the same output layers.
 *
 * <p>Before the condition is tested, the document must carry every layer either branch
 * requires and every layer declared with {@link #requiring(LayerKey...)}, whichever
 * branch then runs. The condition is tested once per document, and an exception it
 * throws reaches the caller unchanged.</p>
 *
 * <p>{@link #requires()} lists the true branch's layers, then the false branch's, then
 * the layers given to {@link #requiring(LayerKey...)}, each once and in that order, so a
 * document that lacks several of them is always reported with the same one.
 * {@link #provides()} keeps the true branch's order, which is also the order in which a
 * skipped delegate's layers are added.</p>
 *
 * <p>This annotator is immutable and safe for concurrent use when its condition and
 * delegates are.</p>
 *
 * @since 3.0.0
 */
public final class ConditionalAnnotator implements DocumentAnnotator {

  private final Predicate<Document> condition;
  private final DocumentAnnotator whenTrue;
  private final DocumentAnnotator whenFalse;
  private final Set<LayerKey<?>> required;
  private final Set<LayerKey<?>> provided;
  private final LayerKey<?>[] requiredLayers;

  /**
   * Creates a conditional annotator with an empty false branch.
   *
   * @param condition The condition selecting whether the delegate runs. Must not be
   *                  {@code null}.
   * @param delegate The annotator to run when the condition is true. Must not be
   *                 {@code null}, and its {@code requires()} and {@code provides()}
   *                 must not return {@code null} or a set containing {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}, or if a layer
   *         set of the delegate is {@code null} or contains {@code null}.
   */
  public ConditionalAnnotator(Predicate<Document> condition, DocumentAnnotator delegate) {
    ParamChecks.requireNonNullArg(condition, "condition");
    ParamChecks.requireNonNullArg(delegate, "delegate");
    this.condition = condition;
    this.whenTrue = delegate;
    this.whenFalse = null;
    required = PredicateLayers.copyOf(delegate.requires(), "delegate.requires()");
    provided = PredicateLayers.copyOf(delegate.provides(), "delegate.provides()");
    requiredLayers = required.toArray(LayerKey<?>[]::new);
  }

  /**
   * Creates a conditional annotator with explicit true and false branches. Both
   * branches must provide the same layers so downstream pipeline contracts do not
   * depend on the condition. The wrapper requires the union of their input layers.
   *
   * @param condition The condition selecting the branch. Must not be {@code null}.
   * @param whenTrue The annotator to run when the condition is true. Must not be
   *                 {@code null}, and its layer sets must not be or contain
   *                 {@code null}.
   * @param whenFalse The annotator to run when the condition does not hold. Must not be
   *                  {@code null}, and its layer sets must not be or contain
   *                  {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}, if a layer
   *         set of a branch is {@code null} or contains {@code null}, or if the branches
   *         provide different layers.
   */
  public ConditionalAnnotator(Predicate<Document> condition, DocumentAnnotator whenTrue,
      DocumentAnnotator whenFalse) {
    ParamChecks.requireNonNullArg(condition, "condition");
    ParamChecks.requireNonNullArg(whenTrue, "whenTrue");
    ParamChecks.requireNonNullArg(whenFalse, "whenFalse");
    final Set<LayerKey<?>> trueProvided =
        PredicateLayers.copyOf(whenTrue.provides(), "whenTrue.provides()");
    final Set<LayerKey<?>> falseProvided =
        PredicateLayers.copyOf(whenFalse.provides(), "whenFalse.provides()");
    if (!trueProvided.equals(falseProvided)) {
      throw new IllegalArgumentException("branches must provide the same layers");
    }
    final Set<LayerKey<?>> branchRequirements =
        new LinkedHashSet<>(PredicateLayers.copyOf(whenTrue.requires(), "whenTrue.requires()"));
    branchRequirements.addAll(
        PredicateLayers.copyOf(whenFalse.requires(), "whenFalse.requires()"));
    this.condition = condition;
    this.whenTrue = whenTrue;
    this.whenFalse = whenFalse;
    required = Collections.unmodifiableSet(branchRequirements);
    provided = trueProvided;
    requiredLayers = required.toArray(LayerKey<?>[]::new);
  }

  /**
   * Creates a conditional annotator that copies a validated one and requires the given
   * layers.
   *
   * @param conditional The conditional annotator to copy.
   * @param required The layers to require.
   */
  private ConditionalAnnotator(ConditionalAnnotator conditional, Set<LayerKey<?>> required) {
    this.condition = conditional.condition;
    this.whenTrue = conditional.whenTrue;
    this.whenFalse = conditional.whenFalse;
    this.required = required;
    this.provided = conditional.provided;
    this.requiredLayers = required.toArray(LayerKey<?>[]::new);
  }

  /**
   * Returns a conditional annotator that also requires the layers its condition reads,
   * so a pipeline sees the dependency and a document without one of them is rejected
   * before the condition runs.
   *
   * @param layers The layers the condition reads. Must not be {@code null}, contain
   *               {@code null}, or contain a layer the branches provide.
   * @return A new conditional annotator with the same condition and branches. Never
   *         {@code null}.
   * @throws IllegalArgumentException Thrown if {@code layers} is {@code null}, contains
   *         {@code null}, or contains a provided layer.
   */
  public ConditionalAnnotator requiring(LayerKey<?>... layers) {
    return new ConditionalAnnotator(this, PredicateLayers.union(required, provided, layers));
  }

  /**
   * {@inheritDoc}
   *
   * Requires all branch inputs before testing the condition, adding empty output layers
   * when the implicit false branch is selected.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, requiredLayers);
    if (condition.test(document)) {
      return whenTrue.annotate(document);
    }
    if (whenFalse != null) {
      return whenFalse.annotate(document);
    }
    Document result = document;
    for (final LayerKey<?> layer : provided) {
      result = withEmpty(result, layer);
    }
    return result;
  }

  /**
   * Adds an empty output layer for a skipped annotation stage.
   *
   * @param document The input document.
   * @param layer The output layer key.
   * @param <T> The annotation value type.
   * @return The document with an empty output layer.
   */
  private <T> Document withEmpty(Document document, LayerKey<T> layer) {
    return document.with(layer, List.of());
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return required;
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return provided;
  }

  /**
   * {@return the class name with the branches, for example
   * {@code ConditionalAnnotator[delegate=TokenizerAnnotator]} or
   * {@code ConditionalAnnotator[whenTrue=..., whenFalse=...]}, which names the
   * conditional in pipeline validation messages}
   */
  @Override
  public String toString() {
    if (whenFalse == null) {
      return getClass().getSimpleName() + "[delegate=" + whenTrue + "]";
    }
    return getClass().getSimpleName() + "[whenTrue=" + whenTrue + ", whenFalse="
        + whenFalse + "]";
  }
}
