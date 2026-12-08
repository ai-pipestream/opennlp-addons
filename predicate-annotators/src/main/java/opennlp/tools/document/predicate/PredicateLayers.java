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
import java.util.Set;

import opennlp.tools.document.LayerKey;
import opennlp.tools.util.ParamChecks;

/**
 * Copies the layers a predicate annotator declares and combines them with the extra
 * layers its predicate reads, keeping their iteration order.
 */
final class PredicateLayers {

  private PredicateLayers() {
  }

  /**
   * Returns a copy of an annotator's declared layers in their iteration order.
   *
   * @param layers The declared layers. Must not be {@code null} or contain {@code null}.
   * @param name How the messages name the set, for example
   *             {@code "delegate.requires()"}.
   * @return An unmodifiable set in iteration order. Never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code layers} is {@code null} or contains
   *         {@code null}.
   */
  static Set<LayerKey<?>> copyOf(Set<LayerKey<?>> layers, String name) {
    ParamChecks.requireNonNullArg(layers, name);
    final Set<LayerKey<?>> copy = new LinkedHashSet<>();
    for (final LayerKey<?> layer : layers) {
      if (layer == null) {
        throw new IllegalArgumentException(name + " must not contain null");
      }
      copy.add(layer);
    }
    return Collections.unmodifiableSet(copy);
  }

  /**
   * Returns the union of the required layers and the extra layers, in that order.
   *
   * @param required The layers already required. Never {@code null}.
   * @param provided The layers the annotator provides. Never {@code null}.
   * @param layers The extra layers. Must not be {@code null}, contain {@code null}, or
   *               contain a layer of {@code provided}.
   * @return An unmodifiable set in iteration order. Never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code layers} is {@code null}, contains
   *         {@code null}, or contains a provided layer.
   */
  static Set<LayerKey<?>> union(Set<LayerKey<?>> required, Set<LayerKey<?>> provided,
      LayerKey<?>... layers) {
    ParamChecks.requireNonNullArg(layers, "layers");
    final Set<LayerKey<?>> union = new LinkedHashSet<>(required);
    for (final LayerKey<?> layer : layers) {
      if (layer == null) {
        throw new IllegalArgumentException("layers must not contain null");
      }
      if (provided.contains(layer)) {
        throw new IllegalArgumentException("layers must not contain the provided layer "
            + layer);
      }
      union.add(layer);
    }
    return Collections.unmodifiableSet(union);
  }
}
