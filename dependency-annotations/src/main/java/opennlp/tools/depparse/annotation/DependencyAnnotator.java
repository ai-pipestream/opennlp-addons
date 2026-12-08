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

package opennlp.tools.depparse.annotation;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import opennlp.tools.depparse.DependencyArc;
import opennlp.tools.depparse.DependencyParser;
import opennlp.tools.depparse.DependencyTree;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.util.ParamChecks;

/**
 * Adapts a {@link DependencyParser} to the document pipeline: reads
 * {@link Layers#SENTENCES}, {@link Layers#TOKENS}, and {@link Layers#POS_TAGS} and
 * provides {@link #DEPENDENCIES}, one {@link DependencyArc} per token.
 *
 * <p>Each sentence is parsed separately with its tokens and tags, the way the parser
 * contract expects its input. The parser's sentence-local head and dependent indices
 * are shifted to positions in the document token layer, so every arc resolves through
 * {@link Layers#TOKENS} without knowing its sentence. Each arc annotation sits on its
 * dependent token's span in original text coordinates. Arcs never cross a sentence
 * boundary, and every sentence that holds tokens has exactly one arc whose head is
 * {@link DependencyArc#ROOT_HEAD}, so the layer is a forest with one tree per
 * sentence.</p>
 *
 * <p>The adapter holds no per-call state; it is as thread-safe as the parser it
 * wraps. The core parsers {@code DependencyParserME} and
 * {@code FeedforwardDependencyParser} are thread-safe, so one adapter over either can
 * annotate documents on many threads at once.</p>
 *
 * @since 3.0.0
 */
public final class DependencyAnnotator implements DocumentAnnotator {

  /**
   * Dependency arcs; one annotation per token, aligned with {@link Layers#TOKENS} by
   * position, anchored on the dependent token's span. An arc's {@code head} and
   * {@code dependent} are positions in {@link Layers#TOKENS}; the head of a sentence
   * root is {@link DependencyArc#ROOT_HEAD}.
   */
  public static final LayerKey<DependencyArc> DEPENDENCIES =
      Layers.key("dependencies", DependencyArc.class);

  private final DependencyParser parser;

  /**
   * Initializes the adapter.
   *
   * @param parser The dependency parser to delegate to. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code parser} is {@code null}.
   */
  public DependencyAnnotator(DependencyParser parser) {
    ParamChecks.requireNonNullArg(parser, "parser");
    this.parser = parser;
  }

  /**
   * Parses the document sentence by sentence and adds the {@link #DEPENDENCIES} layer.
   *
   * <p>The required layers must be present, but they may be empty: a document without
   * sentences or tokens yields a present-but-empty dependency layer. A sentence without
   * tokens is skipped. Arcs are emitted in token layer order. An exception thrown by the
   * parser reaches the caller unchanged.</p>
   *
   * @param document The document to annotate. Must not be {@code null} and must carry
   *                 the {@link Layers#SENTENCES} and {@link Layers#TOKENS} layers, in
   *                 text order, and a {@link Layers#POS_TAGS} layer with exactly one
   *                 tag per token, with every token lying inside a sentence.
   * @return A new {@link Document} with the {@link #DEPENDENCIES} layer added. Never
   *         {@code null}.
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null}, a
   *         required layer is absent, the token and tag layers differ in size, a token
   *         lies outside every sentence under the text-order walk (which is also how a
   *         sentence layer out of text order is reported), the document already carries
   *         {@link #DEPENDENCIES}, or the parser returns {@code null} or a tree whose
   *         size differs from its sentence's token count.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, Layers.SENTENCES, Layers.TOKENS,
        Layers.POS_TAGS);
    DocumentAnnotators.requireAligned(document, Layers.TOKENS, Layers.POS_TAGS);
    final List<Annotation<String>> sentences = document.get(Layers.SENTENCES);
    final List<Annotation<String>> tokens = document.get(Layers.TOKENS);
    final List<Annotation<String>> tags = document.get(Layers.POS_TAGS);
    final List<Annotation<DependencyArc>> arcs = new ArrayList<>(tokens.size());
    DocumentAnnotators.forEachSentence(sentences, tokens, (first, words) -> {
      final String[] posTags = DocumentAnnotators.values(tags, first, words.length);
      final DependencyTree tree = parser.parse(words, posTags);
      if (tree == null) {
        throw new IllegalArgumentException("parser returned no dependency tree");
      }
      if (tree.size() != words.length) {
        throw new IllegalArgumentException("parser returned a tree over " + tree.size()
            + " tokens for a sentence of " + words.length + " tokens");
      }
      for (int i = 0; i < words.length; i++) {
        final int head = tree.headOf(i);
        arcs.add(new Annotation<>(tokens.get(first + i).span(), new DependencyArc(
            head == DependencyArc.ROOT_HEAD ? DependencyArc.ROOT_HEAD : first + head,
            first + i, tree.relationOf(i))));
      }
    });
    return document.with(DEPENDENCIES, arcs);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return Set.of(Layers.SENTENCES, Layers.TOKENS, Layers.POS_TAGS);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(DEPENDENCIES);
  }

  /**
   * {@return the adapter's simple class name, which names it in pipeline validation
   * messages}
   */
  @Override
  public String toString() {
    return getClass().getSimpleName();
  }
}
