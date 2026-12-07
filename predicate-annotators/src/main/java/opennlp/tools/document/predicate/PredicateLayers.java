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

/**
 * Combines the layers a predicate annotator requires with the extra layers its predicate
 * reads.
 */
final class PredicateLayers {

  private PredicateLayers() {
  }

  /**
   * Returns the union of the required layers and the extra layers, in that order.
   *
   * @param required The layers already required. Never {@code null}.
   * @param layers The extra layers. Must not be {@code null} or contain {@code null}.
   * @return An unmodifiable set in iteration order. Never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code layers} is {@code null} or contains
   *         {@code null}.
   */
  static Set<LayerKey<?>> union(Set<LayerKey<?>> required, LayerKey<?>... layers) {
    if (layers == null) {
      throw new IllegalArgumentException("layers must not be null");
    }
    final Set<LayerKey<?>> union = new LinkedHashSet<>(required);
    for (final LayerKey<?> layer : layers) {
      if (layer == null) {
        throw new IllegalArgumentException("layers must not contain null");
      }
      union.add(layer);
    }
    return Collections.unmodifiableSet(union);
  }
}
