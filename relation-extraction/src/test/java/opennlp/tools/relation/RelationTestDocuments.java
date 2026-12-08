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

package opennlp.tools.relation;

import java.util.ArrayList;
import java.util.List;

import opennlp.tools.depparse.DependencyArc;
import opennlp.tools.depparse.annotation.DependencyAnnotator;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.util.Span;

/**
 * The analyzed documents shared by the relation extraction tests.
 */
final class RelationTestDocuments {

  /** The text of {@link #acquisition()}. */
  static final String ACQUISITION_TEXT = "Acme Corp acquired Bolt in 2024.";

  /** Prevents construction of this utility class. */
  private RelationTestDocuments() {
  }

  /**
   * Anchors each arc on its dependent token's span.
   *
   * @param tokens The token layer.
   * @param arcs The arcs, in any order.
   * @return The dependency layer, one annotation per arc in the order of {@code arcs}.
   */
  static List<Annotation<DependencyArc>> dependencyLayer(
      List<Annotation<String>> tokens, List<DependencyArc> arcs) {
    final List<Annotation<DependencyArc>> dependencies = new ArrayList<>(arcs.size());
    for (final DependencyArc arc : arcs) {
      dependencies.add(new Annotation<>(tokens.get(arc.dependent()).span(), arc));
    }
    return dependencies;
  }

  /**
   * Builds {@value #ACQUISITION_TEXT} with Universal Dependencies arcs and the entities
   * {@code Acme Corp} (organization), {@code Bolt} (organization) and {@code 2024}
   * (date), in that order.
   *
   * @return The document. Never {@code null}.
   */
  static Document acquisition() {
    return acquisition("nsubj", "2024", "date");
  }

  /**
   * Builds {@link #acquisition()} with another label on the arc from {@code Corp} to
   * {@code acquired}.
   *
   * @param subjectLabel The label of the subject arc.
   * @return The document. Never {@code null}.
   */
  static Document acquisition(String subjectLabel) {
    return acquisition(subjectLabel, "2024", "date");
  }

  /**
   * Builds {@link #acquisition()} with another word after {@code in}, for example
   * {@code Acme Corp acquired Bolt in Berlin.} with {@code Berlin} as a place.
   *
   * @param oblique The single-token word after {@code in}.
   * @param obliqueType The entity type of that word.
   * @return The document. Never {@code null}.
   */
  static Document acquisitionIn(String oblique, String obliqueType) {
    return acquisition("nsubj", oblique, obliqueType);
  }

  private static Document acquisition(String subjectLabel, String oblique,
      String obliqueType) {
    final int obliqueEnd = 27 + oblique.length();
    final List<Annotation<String>> tokens = List.of(
        new Annotation<>(new Span(0, 4), "Acme"),
        new Annotation<>(new Span(5, 9), "Corp"),
        new Annotation<>(new Span(10, 18), "acquired"),
        new Annotation<>(new Span(19, 23), "Bolt"),
        new Annotation<>(new Span(24, 26), "in"),
        new Annotation<>(new Span(27, obliqueEnd), oblique),
        new Annotation<>(new Span(obliqueEnd, obliqueEnd + 1), "."));
    final List<DependencyArc> arcs = List.of(
        new DependencyArc(1, 0, "compound"),
        new DependencyArc(2, 1, subjectLabel),
        new DependencyArc(DependencyArc.ROOT_HEAD, 2, "root"),
        new DependencyArc(2, 3, "obj"),
        new DependencyArc(5, 4, "case"),
        new DependencyArc(2, 5, "obl"),
        new DependencyArc(2, 6, "punct"));
    return Document.of("Acme Corp acquired Bolt in " + oblique + ".")
        .with(Layers.TOKENS, tokens)
        .with(Layers.ENTITIES, List.of(
            new Annotation<>(new Span(0, 9), "organization"),
            new Annotation<>(new Span(19, 23), "organization"),
            new Annotation<>(new Span(27, obliqueEnd), obliqueType)))
        .with(DependencyAnnotator.DEPENDENCIES, dependencyLayer(tokens, arcs));
  }
}
