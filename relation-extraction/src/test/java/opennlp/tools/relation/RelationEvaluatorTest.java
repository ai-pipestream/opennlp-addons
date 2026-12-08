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

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.util.ObjectStreamUtils;
import opennlp.tools.util.Span;
import opennlp.tools.util.eval.EvaluationMonitor;
import opennlp.tools.util.eval.FMeasure;

import static opennlp.tools.relation.RelationTestDocuments.ACQUISITION_TEXT;
import static opennlp.tools.relation.RelationTestDocuments.acquisition;

/**
 * Tests the relation evaluator on the acquisition document, whose entities are
 * {@code Acme Corp} (0), {@code Bolt} (1) and {@code 2024} (2).
 */
public class RelationEvaluatorTest {

  private static final double DELTA = 1e-12;

  private static final RelationMention ACQUISITION = new RelationMention("acquisition", 0, 1);

  private static final RelationMention ACQUISITION_DATE =
      new RelationMention("acquisition_date", 1, 2);

  private static final RelationPattern ACQUISITION_PATTERN =
      new RelationPattern("acquisition", "<nsubj >obj", "acquired");

  private static final RelationPattern ACQUISITION_DATE_PATTERN =
      new RelationPattern("acquisition_date", "<obj >obl", null);

  /**
   * Adds gold relations to the acquisition document. Every gold annotation covers the
   * whole text, since the evaluator does not compare spans.
   *
   * @param gold The gold relations.
   * @return The reference document. Never {@code null}.
   */
  private static Document reference(RelationMention... gold) {
    final List<Annotation<RelationMention>> relations = new ArrayList<>();
    for (final RelationMention relation : gold) {
      relations.add(new Annotation<>(new Span(0, ACQUISITION_TEXT.length()), relation));
    }
    return acquisition().with(RelationAnnotator.RELATIONS, relations);
  }

  private static RelationEvaluator evaluator(RelationPattern... patterns) {
    return new RelationEvaluator(new RelationAnnotator(List.of(patterns)));
  }

  private static void assertScores(double precision, double recall, double fmeasure,
      FMeasure scores) {
    Assertions.assertEquals(precision, scores.getPrecisionScore(), DELTA, "precision");
    Assertions.assertEquals(recall, scores.getRecallScore(), DELTA, "recall");
    Assertions.assertEquals(fmeasure, scores.getFMeasure(), DELTA, "F-measure");
  }

  @Test
  void testPatternsThatReproduceTheGoldRelationsScoreOne() {
    final RelationEvaluator evaluator =
        evaluator(ACQUISITION_PATTERN, ACQUISITION_DATE_PATTERN);

    evaluator.evaluateSample(reference(ACQUISITION, ACQUISITION_DATE));

    assertScores(1, 1, 1, evaluator.getFMeasure());
  }

  /**
   * The reversed path binds Bolt as the buyer: one of two predictions is correct and one
   * of two gold relations is found.
   */
  @Test
  void testWrongAndMissingRelationsLowerPrecisionAndRecall() {
    final RelationEvaluator evaluator = evaluator(
        new RelationPattern("acquisition", "<nsubj >obj", null),
        new RelationPattern("acquisition", "<obj >nsubj", null));

    evaluator.evaluateSample(reference(ACQUISITION, ACQUISITION_DATE));

    assertScores(0.5, 0.5, 0.5, evaluator.getFMeasure());
  }

  @Test
  void testScoresAccumulateOverDocuments() throws IOException {
    final RelationEvaluator evaluator = evaluator(ACQUISITION_PATTERN);

    evaluator.evaluate(ObjectStreamUtils.createObjectStream(
        reference(ACQUISITION, ACQUISITION_DATE), reference(ACQUISITION)));

    assertScores(1, 2.0 / 3, 0.8, evaluator.getFMeasure());
  }

  /**
   * Without deduplication, core's count of true positives would match each gold copy
   * with each predicted copy and report a precision above one.
   */
  @Test
  void testRepeatedRelationsCountOnce() {
    final RelationEvaluator evaluator =
        evaluator(ACQUISITION_PATTERN, ACQUISITION_PATTERN, ACQUISITION_DATE_PATTERN);

    evaluator.evaluateSample(reference(ACQUISITION, ACQUISITION, ACQUISITION_DATE));

    assertScores(1, 1, 1, evaluator.getFMeasure());
  }

  @Test
  void testSpansOfGoldRelationsAreNotCompared() {
    final RelationEvaluator evaluator = evaluator(ACQUISITION_PATTERN);

    evaluator.evaluateSample(acquisition().with(RelationAnnotator.RELATIONS,
        List.of(new Annotation<>(new Span(0, 4), ACQUISITION))));

    assertScores(1, 1, 1, evaluator.getFMeasure());
  }

  @Test
  void testEmptyGoldAndNoPredictionsKeepTheInitialScores() {
    final RelationEvaluator evaluator =
        evaluator(new RelationPattern("employment", "<nsubj >obj", "hired"));

    evaluator.evaluateSample(reference());

    assertScores(0, 0, -1, evaluator.getFMeasure());
  }

  @Test
  void testMonitorsSeeTheReferenceOrThePredictedDocument() {
    final List<Document> correct = new ArrayList<>();
    final List<Document> wrong = new ArrayList<>();
    final EvaluationMonitor<Document> monitor = new EvaluationMonitor<>() {
      @Override
      public void correctlyClassified(Document reference, Document prediction) {
        Assertions.assertSame(reference, prediction);
        correct.add(reference);
      }

      @Override
      public void misclassified(Document reference, Document prediction) {
        wrong.add(prediction);
      }
    };
    final RelationEvaluator evaluator = new RelationEvaluator(
        new RelationAnnotator(List.of(ACQUISITION_PATTERN)), monitor, null);
    final Document complete = reference(ACQUISITION);
    final Document incomplete = reference(ACQUISITION, ACQUISITION_DATE);

    evaluator.evaluateSample(complete);
    evaluator.evaluateSample(incomplete);

    Assertions.assertEquals(List.of(complete), correct);
    Assertions.assertEquals(1, wrong.size());
    Assertions.assertEquals(List.of(new Annotation<>(new Span(0, 23), ACQUISITION)),
        wrong.get(0).get(RelationAnnotator.RELATIONS));
    Assertions.assertEquals(List.of(ACQUISITION, ACQUISITION_DATE),
        incomplete.get(RelationAnnotator.RELATIONS).stream().map(Annotation::value).toList());
  }

  @Test
  void testNullAnnotatorIsRejected() {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationEvaluator(null));
    Assertions.assertEquals("annotator must not be null", e.getMessage());
  }

  @Test
  void testReferenceWithoutGoldRelationsIsRejected() {
    final RelationEvaluator evaluator = evaluator(ACQUISITION_PATTERN);

    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> evaluator.evaluateSample(acquisition()));
    Assertions.assertEquals("document lacks the required layer "
        + RelationAnnotator.RELATIONS, e.getMessage());
  }

  @Test
  void testNullReferenceIsRejected() {
    final RelationEvaluator evaluator = evaluator(ACQUISITION_PATTERN);

    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> evaluator.evaluateSample(null));
    Assertions.assertEquals("document must not be null", e.getMessage());
  }

  @Test
  void testGoldRelationOutsideTheEntityLayerIsRejected() {
    final RelationEvaluator evaluator = evaluator(ACQUISITION_PATTERN);
    final Document reference = reference(new RelationMention("acquisition", 0, 3));

    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> evaluator.evaluateSample(reference));
    Assertions.assertEquals("gold relation RelationMention[type=acquisition, subject=0,"
        + " object=3] refers to an entity outside the entity layer of 3 entities",
        e.getMessage());
  }

  @Test
  void testReferenceTheAnnotatorRejectsIsRejected() {
    final RelationEvaluator evaluator = evaluator(ACQUISITION_PATTERN);
    final Document withoutEntities = Document.of(ACQUISITION_TEXT)
        .with(Layers.TOKENS, acquisition().get(Layers.TOKENS))
        .with(RelationAnnotator.RELATIONS, List.of());

    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> evaluator.evaluateSample(withoutEntities));
    Assertions.assertEquals("document lacks the required layer " + Layers.ENTITIES,
        e.getMessage());
  }
}
