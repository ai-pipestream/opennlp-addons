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

import java.io.IOException;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import opennlp.tools.depparse.DependencyArc;
import opennlp.tools.depparse.DependencyParserME;
import opennlp.tools.depparse.DependencySample;
import opennlp.tools.depparse.DependencyTree;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnalyzer;
import opennlp.tools.document.Layers;
import opennlp.tools.postag.POSTaggerAnnotator;
import opennlp.tools.sentdetect.SentenceDetectorAnnotator;
import opennlp.tools.tokenize.TokenizerAnnotator;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Tests dependency annotation in a complete raw-text document pipeline. */
public class DependencyAnnotatorPipelineTest {

  private static final String TEXT = "the dog barks. she eats fish.";

  private static final Map<String, String> LEXICON = Map.of(
      "the", "DT", "dog", "NN", "barks", "VBZ",
      "she", "PRP", "eats", "VBZ", "fish", "NN");

  private static DependencyParserME parser;

  @BeforeAll
  static void trainParser() throws IOException {
    parser = TestPipelineComponents.trainParser(List.of(
        new DependencySample(
            new String[] {"the", "dog", "barks"},
            new String[] {"DT", "NN", "VBZ"},
            DependencyTree.of(new int[] {1, 2, -1},
                new String[] {"det", "nsubj", "root"})),
        new DependencySample(
            new String[] {"she", "eats", "fish"},
            new String[] {"PRP", "VBZ", "NN"},
            DependencyTree.of(new int[] {1, -1, 1},
                new String[] {"nsubj", "root", "obj"})),
        new DependencySample(new String[] {"barks"}, new String[] {"VBZ"},
            DependencyTree.of(new int[] {-1}, new String[] {"root"}))));
  }

  private static DocumentAnalyzer pipeline() {
    return DocumentAnalyzer.builder()
        .add(new SentenceDetectorAnnotator(TestPipelineComponents.PERIOD_SPLITTER))
        .add(new TokenizerAnnotator(TestPipelineComponents.WORD_TOKENIZER))
        .add(new POSTaggerAnnotator(TestPipelineComponents.lexiconTagger(LEXICON)))
        .add(new DependencyAnnotator(parser))
        .build();
  }

  @Test
  void testTwoSentenceTextYieldsOneExactArcPerTokenInDocumentCoordinates() {
    final Document document = pipeline().analyze(TEXT);

    assertEquals(2, document.get(Layers.SENTENCES).size());
    assertEquals(6, document.get(Layers.TOKENS).size());

    final List<Annotation<DependencyArc>> arcs =
        document.get(DependencyAnnotator.DEPENDENCIES);
    assertEquals(6, arcs.size());

    final int[] heads = {1, 2, DependencyArc.ROOT_HEAD, 4, DependencyArc.ROOT_HEAD, 4};
    final String[] relations = {"det", "nsubj", "root", "nsubj", "root", "obj"};
    final Span[] spans = {new Span(0, 3), new Span(4, 7), new Span(8, 13),
        new Span(15, 18), new Span(19, 23), new Span(24, 28)};
    for (int i = 0; i < arcs.size(); i++) {
      final Annotation<DependencyArc> arc = arcs.get(i);
      assertEquals(spans[i], arc.span(), "span of arc " + i);
      assertEquals(heads[i], arc.value().head(), "head of arc " + i);
      assertEquals(i, arc.value().dependent(), "dependent of arc " + i);
      assertEquals(relations[i], arc.value().relation(), "relation of arc " + i);
    }
  }

  @Test
  void testSecondSentenceArcsResolveToTheOriginalText() {
    final Document document = pipeline().analyze(TEXT);
    final List<Annotation<DependencyArc>> arcs =
        document.get(DependencyAnnotator.DEPENDENCIES);

    final Annotation<DependencyArc> she = arcs.get(3);
    assertEquals(new Span(15, 18), she.span());
    assertEquals("she", she.span().getCoveredText(document.text()).toString());
    assertEquals("nsubj", she.value().relation());

    assertEquals(4, she.value().head());
    final Annotation<String> head = document.get(Layers.TOKENS).get(she.value().head());
    assertEquals("eats", head.value());
    assertEquals(new Span(19, 23), head.span());
    assertEquals("eats", head.span().getCoveredText(document.text()).toString());
  }

  @Test
  void testSingleTokenSentenceParsesToARootArc() {
    final Document document = pipeline().analyze("barks.");
    final List<Annotation<DependencyArc>> arcs =
        document.get(DependencyAnnotator.DEPENDENCIES);
    assertEquals(1, arcs.size());
    assertEquals(new Span(0, 5), arcs.get(0).span());
    assertEquals(DependencyArc.ROOT_HEAD, arcs.get(0).value().head());
    assertEquals(0, arcs.get(0).value().dependent());
    assertEquals("root", arcs.get(0).value().relation());
  }

  @Test
  void testTextWithZeroSentencesYieldsAnEmptyDependencyLayer() {
    final Document document = pipeline().analyze("");
    assertEquals(List.of(), document.get(Layers.TOKENS));
    assertEquals(List.of(), document.get(DependencyAnnotator.DEPENDENCIES));
  }
}
