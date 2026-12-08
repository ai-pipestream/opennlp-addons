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

package opennlp.tools.glossary;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.Function;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.util.ParamChecks;

/**
 * Adds glossary matches to a document as the {@link #GLOSSARY} annotation layer.
 *
 * <p>A {@link GlossaryMatcher} receives the document text and requires no input layer. A
 * {@link TokenValueGlossaryMatcher} receives the annotations of one value layer, such as
 * the lemmas of {@code LemmatizerAnnotator} or the stems of {@code StemmerAnnotator}, and
 * requires that layer. An existing glossary layer is rejected before matching begins.</p>
 *
 * @since 3.0.0
 */
public final class GlossaryAnnotator implements DocumentAnnotator {

  /**
   * Glossary hits; each annotation covers one hit and carries its {@link GlossaryMatch}.
   */
  public static final LayerKey<GlossaryMatch> GLOSSARY =
      Layers.key("glossary", GlossaryMatch.class);

  /** The name of the matcher argument in messages. */
  private static final String MATCHER = "matcher";

  /** Produces the hits this annotator records as a layer. */
  private final Function<Document, List<GlossaryMatch>> matcher;

  /** The layers the matcher reads; empty when it reads the document text. */
  private final Set<LayerKey<?>> requires;

  /**
   * Initializes the adapter.
   *
   * @param matcher The matcher to delegate to. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code matcher} is {@code null}.
   */
  public GlossaryAnnotator(GlossaryMatcher matcher) {
    ParamChecks.requireNonNullArg(matcher, MATCHER);
    this.matcher = document -> matcher.match(document.text());
    this.requires = Set.of();
  }

  /**
   * Initializes the adapter over a token value layer.
   *
   * @param matcher The matcher to delegate to. Must not be {@code null}.
   * @param valueLayer The layer whose annotations are the tokens and their values, such as
   *                   lemmas or stems. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code matcher} or {@code valueLayer} is
   *         {@code null}.
   */
  public GlossaryAnnotator(TokenValueGlossaryMatcher matcher, LayerKey<String> valueLayer) {
    ParamChecks.requireNonNullArg(matcher, MATCHER);
    ParamChecks.requireNonNullArg(valueLayer, "valueLayer");
    this.matcher = document -> {
      DocumentAnnotators.requireLayers(document, valueLayer);
      return matcher.match(document.get(valueLayer));
    };
    this.requires = Set.of(valueLayer);
  }

  /**
   * {@inheritDoc} Adds the {@link #GLOSSARY} layer, including when no matches are found.
   *
   * @throws IllegalArgumentException Thrown if the document already contains
   *         {@link #GLOSSARY}, or lacks the value layer this annotator reads.
   */
  @Override
  public Document annotate(Document document) {
    ParamChecks.requireNonNullArg(document, "document");
    if (document.layers().contains(GLOSSARY)) {
      throw new IllegalArgumentException("layer is already present: " + GLOSSARY);
    }
    final List<Annotation<GlossaryMatch>> hits = new ArrayList<>();
    for (final GlossaryMatch match : matcher.apply(document)) {
      hits.add(new Annotation<>(match.span(), match));
    }
    return document.with(GLOSSARY, hits);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return requires;
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(GLOSSARY);
  }

  /**
   * {@return the simple class name, which names this annotator in pipeline messages}
   */
  @Override
  public String toString() {
    return getClass().getSimpleName();
  }
}
