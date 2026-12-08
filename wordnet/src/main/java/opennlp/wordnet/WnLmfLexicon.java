/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package opennlp.wordnet;

import java.util.List;
import java.util.Map;
import java.util.Optional;
import javax.xml.namespace.QName;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.wordnet.LexicalKnowledgeBase;

/**
 * One lexicon in a WN-LMF lexical resource, with its identity, metadata, and independently
 * queryable knowledge base.
 *
 * <p>The {@link #metadata()} map contains every XML attribute on the {@code Lexicon} element
 * except {@code id}, {@code label}, {@code language}, and {@code version}. Keys are namespace-aware
 * {@link QName} values, so Dublin Core attributes do not collide with unqualified attributes.
 * The dependency list preserves the source order of WN-LMF {@code Requires} declarations. It is
 * descriptive metadata only; parsing does not resolve or load the referenced lexicons.</p>
 *
 * <p>For an ordinary {@code Lexicon}, {@link #extensionOf()} is empty. For a lexicon composed
 * from a WN-LMF {@code LexiconExtension}, it carries the exact {@code Extends} reference, the
 * identity components describe the extension itself, and {@link #knowledgeBase()} contains the
 * resolved base plus the extension's additive content. {@code Extends} is never mixed into
 * {@link #dependencies()}. The list and maps are immutable. Thread safety of the
 * knowledge base depends on its implementation.</p>
 *
 * @param id            The WN-LMF lexicon id. Must not be {@code null} or empty.
 * @param label         The human-readable label. Must not be {@code null} or empty.
 * @param language      The BCP 47 language tag carried by the source. Must not be {@code null} or
 *                      empty.
 * @param version       The source's version string. Must not be {@code null} or empty.
 * @param metadata      The remaining Lexicon attributes. Must not be {@code null} and must not
 *                      contain null keys or values.
 * @param dependencies  The required lexicons in source order. Must not be {@code null} and must
 *                      not contain null elements.
 * @param extensionOf   The {@code Extends} reference of a composed {@code LexiconExtension}, or
 *                      empty for an ordinary lexicon. Must not be {@code null}.
 * @param knowledgeBase The independently queryable lexicon. Must not be {@code null}.
 * @since 3.0.0
 */
public record WnLmfLexicon(
    String id,
    String label,
    String language,
    String version,
    Map<QName, String> metadata,
    List<WnLmfDependency> dependencies,
    Optional<WnLmfDependency> extensionOf,
    LexicalKnowledgeBase knowledgeBase) {

  /**
   * Creates a WN-LMF lexicon descriptor.
   *
   * @throws IllegalArgumentException Thrown if a component violates its documented constraint.
   */
  public WnLmfLexicon {
    ParamChecks.requireNonEmpty(id, "id");
    ParamChecks.requireNonEmpty(label, "label");
    ParamChecks.requireNonEmpty(language, "language");
    ParamChecks.requireNonEmpty(version, "version");
    ParamChecks.requireNonNullArg(metadata, "metadata");
    for (final Map.Entry<QName, String> entry : metadata.entrySet()) {
      if (entry.getKey() == null || entry.getValue() == null) {
        throw new IllegalArgumentException("metadata must not contain null keys or values");
      }
    }
    ParamChecks.requireNonNullArg(dependencies, "dependencies");
    for (final WnLmfDependency dependency : dependencies) {
      if (dependency == null) {
        throw new IllegalArgumentException("dependencies must not contain null");
      }
    }
    ParamChecks.requireNonNullArg(extensionOf, "extensionOf");
    ParamChecks.requireNonNullArg(knowledgeBase, "knowledgeBase");
    metadata = Map.copyOf(metadata);
    dependencies = List.copyOf(dependencies);
  }

  /**
   * Creates a descriptor for a lexicon without an extension base.
   *
   * @param id            The WN-LMF lexicon id. Must not be {@code null} or empty.
   * @param label         The human-readable label. Must not be {@code null} or empty.
   * @param language      The BCP 47 language tag. Must not be {@code null} or empty.
   * @param version       The source's version string. Must not be {@code null} or empty.
   * @param metadata      The remaining Lexicon attributes. Must not be {@code null}.
   * @param dependencies  The required lexicons in source order. Must not be {@code null}.
   * @param knowledgeBase The independently queryable lexicon. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if a component violates its documented constraint.
   * @since 3.0.0
   */
  public WnLmfLexicon(String id, String label, String language, String version,
      Map<QName, String> metadata, List<WnLmfDependency> dependencies,
      LexicalKnowledgeBase knowledgeBase) {
    this(id, label, language, version, metadata, dependencies, Optional.empty(), knowledgeBase);
  }
}
