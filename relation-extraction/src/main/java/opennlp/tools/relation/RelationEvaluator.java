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

import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.eval.EvaluationMonitor;
import opennlp.tools.util.eval.Evaluator;
import opennlp.tools.util.eval.FMeasure;

/**
 * Measures a {@link RelationAnnotator} against documents that carry gold relations and
 * reports precision, recall, and F-measure through {@link FMeasure}.
 *
 * <p>A reference document carries the layers the annotator reads and the gold
 * {@link RelationAnnotator#RELATIONS} layer. The evaluator runs the annotator on a copy
 * of the reference without the gold layer, so the predicted relations index the same
 * entity layer as the gold ones and are compared as {@link RelationMention} values: a
 * predicted relation is correct when a gold relation has the same type, subject, and
 * object. Each side counts every distinct relation once, so a relation that two patterns
 * produce, or that the gold layer lists twice, counts as one. Annotation spans are not
 * compared.</p>
 *
 * <p>The scores accumulate over every evaluated document. An evaluator is not safe for
 * use by several threads at once.</p>
 *
 * @since 3.0.0
 */
public final class RelationEvaluator extends Evaluator<Document> {

  private final RelationAnnotator annotator;
  private final FMeasure fmeasure = new FMeasure();

  /**
   * Initializes the evaluator.
   *
   * @param annotator The annotator to evaluate. Must not be {@code null}.
   * @param listeners The monitors told about each evaluated document; {@code null}
   *                  entries are ignored. A document counts as correctly classified when
   *                  the distinct predicted relations equal the distinct gold relations.
   * @throws IllegalArgumentException Thrown if {@code annotator} is {@code null}.
   */
  @SafeVarargs
  public RelationEvaluator(RelationAnnotator annotator,
      EvaluationMonitor<Document>... listeners) {
    super(listeners);
    this.annotator = ParamChecks.requireNonNullArg(annotator, "annotator");
  }

  /**
   * {@inheritDoc}
   *
   * <p>Annotates a copy of {@code reference} without its gold relations and adds the
   * gold and the predicted relations to the scores. The reference document itself is
   * returned when the distinct predicted relations equal the distinct gold relations,
   * so the monitors see it as correctly classified; otherwise the annotated copy is
   * returned, carrying the predicted relations in its
   * {@link RelationAnnotator#RELATIONS} layer.</p>
   *
   * @throws IllegalArgumentException Thrown if {@code reference} is {@code null}, lacks
   *         the {@link RelationAnnotator#RELATIONS} layer, holds a gold relation whose
   *         subject or object lies outside its entity layer, or is rejected by
   *         {@link RelationAnnotator#annotate(Document)}.
   */
  @Override
  protected Document processSample(Document reference) {
    DocumentAnnotators.requireLayers(reference, RelationAnnotator.RELATIONS);
    final Document predicted = annotator.annotate(withoutGoldRelations(reference));
    final List<Annotation<RelationMention>> gold = reference.get(RelationAnnotator.RELATIONS);
    final int entities = reference.get(Layers.ENTITIES).size();
    for (final Annotation<RelationMention> relation : gold) {
      if (relation.value().subject() >= entities || relation.value().object() >= entities) {
        throw new IllegalArgumentException("gold relation " + relation.value()
            + " refers to an entity outside the entity layer of " + entities + " entities");
      }
    }
    final Set<RelationMention> expected = distinct(gold);
    final Set<RelationMention> found = distinct(predicted.get(RelationAnnotator.RELATIONS));
    fmeasure.updateScores(expected.toArray(), found.toArray());
    return expected.equals(found) ? reference : predicted;
  }

  /**
   * {@return the precision, recall, and F-measure accumulated over every evaluated
   * document}
   */
  public FMeasure getFMeasure() {
    return fmeasure;
  }

  /**
   * Copies a document with every layer except the gold relations.
   *
   * @param reference The reference document.
   * @return A new document over the same text. Never {@code null}.
   */
  private Document withoutGoldRelations(Document reference) {
    Document copy = Document.of(reference.text());
    for (final LayerKey<?> layer : reference.layers()) {
      if (!layer.equals(RelationAnnotator.RELATIONS)) {
        copy = copyLayer(reference, layer, copy);
      }
    }
    return copy;
  }

  /**
   * Adds one layer of a document to another document.
   *
   * @param source The document that holds the layer.
   * @param layer The layer to copy.
   * @param target The document that receives the layer.
   * @param <T> The type of the layer's annotation values.
   * @return A new document with the layer added. Never {@code null}.
   */
  private <T> Document copyLayer(Document source, LayerKey<T> layer, Document target) {
    return target.with(layer, source.get(layer));
  }

  /**
   * Collects the distinct relations of a relation layer in layer order.
   *
   * @param relations The relation layer.
   * @return The distinct relation values. Never {@code null}.
   */
  private Set<RelationMention> distinct(List<Annotation<RelationMention>> relations) {
    final Set<RelationMention> values = new LinkedHashSet<>();
    for (final Annotation<RelationMention> relation : relations) {
      values.add(relation.value());
    }
    return values;
  }
}
