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
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.util.ObjectStreamUtils;
import opennlp.tools.util.Span;
import opennlp.tools.util.eval.FMeasure;

/** Runs the examples of the relation extraction chapter of the add-ons manual. */
public class RelationExtractionExampleTest {

  @Test
  void testTwoPatternsExtractTwoRelations() {
    final Document input = RelationTestDocuments.acquisition();
    final RelationAnnotator annotator = new RelationAnnotator(List.of(
        new RelationPattern("acquisition", "<nsubj >obj", "acquired"),
        new RelationPattern("acquisition_date", "<obj >obl", null)));

    final Document annotated = annotator.annotate(input);

    final List<Annotation<RelationMention>> relations =
        annotated.get(RelationAnnotator.RELATIONS);
    Assertions.assertEquals(2, relations.size());

    final Annotation<RelationMention> acquisition = relations.get(0);
    Assertions.assertEquals(new RelationMention("acquisition", 0, 1), acquisition.value());
    Assertions.assertEquals(new Span(0, 23), acquisition.span());
    Assertions.assertEquals("Acme Corp acquired Bolt", annotated.text().subSequence(
        acquisition.span().getStart(), acquisition.span().getEnd()).toString());

    final Annotation<RelationMention> acquisitionDate = relations.get(1);
    Assertions.assertEquals(new RelationMention("acquisition_date", 1, 2),
        acquisitionDate.value());
    Assertions.assertEquals(new Span(19, 31), acquisitionDate.span());
    Assertions.assertEquals("Bolt in 2024", annotated.text().subSequence(
        acquisitionDate.span().getStart(), acquisitionDate.span().getEnd()).toString());
  }

  @Test
  void testAnnotateAddsTheLayerWithoutTouchingTheInput() {
    final Document input = RelationTestDocuments.acquisition();
    final RelationAnnotator annotator = new RelationAnnotator(List.of(
        new RelationPattern("acquisition", "<nsubj >obj", "acquired")));

    final Document annotated = annotator.annotate(input);

    Assertions.assertTrue(annotated.layers().contains(RelationAnnotator.RELATIONS));
    Assertions.assertFalse(input.layers().contains(RelationAnnotator.RELATIONS));
    Assertions.assertTrue(input.get(RelationAnnotator.RELATIONS).isEmpty());
    Assertions.assertEquals(1, annotated.get(RelationAnnotator.RELATIONS).size());
  }

  @Test
  void testEntityTypesTellADateFromAPlace() {
    final RelationAnnotator annotator = new RelationAnnotator(List.of(
        new RelationPattern("acquisition_date", "<obj >obl", null,
            "organization", "date")));

    final Document date = annotator.annotate(RelationTestDocuments.acquisition());
    final Document place = annotator.annotate(
        RelationTestDocuments.acquisitionIn("Berlin", "place"));

    Assertions.assertEquals(List.of(new Annotation<>(new Span(19, 31),
        new RelationMention("acquisition_date", 1, 2))),
        date.get(RelationAnnotator.RELATIONS));
    Assertions.assertTrue(place.get(RelationAnnotator.RELATIONS).isEmpty());
  }

  @Test
  void testEvaluatingPatternsAgainstGoldRelations() throws IOException {
    final Document reference = RelationTestDocuments.acquisition()
        .with(RelationAnnotator.RELATIONS, List.of(
            new Annotation<>(new Span(0, 23), new RelationMention("acquisition", 0, 1)),
            new Annotation<>(new Span(19, 31),
                new RelationMention("acquisition_date", 1, 2))));
    final RelationAnnotator annotator = new RelationAnnotator(List.of(
        new RelationPattern("acquisition", "<nsubj >obj", "acquired"),
        new RelationPattern("acquisition_date", "<nsubj >obl", null)));
    final RelationEvaluator evaluator = new RelationEvaluator(annotator);

    evaluator.evaluate(ObjectStreamUtils.createObjectStream(reference));

    final FMeasure scores = evaluator.getFMeasure();
    Assertions.assertEquals(0.5, scores.getPrecisionScore());
    Assertions.assertEquals(0.5, scores.getRecallScore());
    Assertions.assertEquals(0.5, scores.getFMeasure());
  }
}
