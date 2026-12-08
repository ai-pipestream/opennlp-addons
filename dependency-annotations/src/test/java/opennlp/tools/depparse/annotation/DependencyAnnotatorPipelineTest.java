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
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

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

  /** The arcs of {@link #TEXT}, with heads and dependents in document coordinates. */
  private static final List<Annotation<DependencyArc>> TEXT_ARCS = List.of(
      new Annotation<>(new Span(0, 3), new DependencyArc(1, 0, "det")),
      new Annotation<>(new Span(4, 7), new DependencyArc(2, 1, "nsubj")),
      new Annotation<>(new Span(8, 13), new DependencyArc(DependencyArc.ROOT_HEAD, 2, "root")),
      new Annotation<>(new Span(15, 18), new DependencyArc(4, 3, "nsubj")),
      new Annotation<>(new Span(19, 23), new DependencyArc(DependencyArc.ROOT_HEAD, 4, "root")),
      new Annotation<>(new Span(24, 28), new DependencyArc(4, 5, "obj")));

  private static final int THREADS = 8;

  private static final int DOCUMENTS = 200;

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

  private static Document tagged(String text) {
    return DocumentAnalyzer.builder()
        .add(new SentenceDetectorAnnotator(TestPipelineComponents.PERIOD_SPLITTER))
        .add(new TokenizerAnnotator(TestPipelineComponents.WORD_TOKENIZER))
        .add(new POSTaggerAnnotator(TestPipelineComponents.lexiconTagger(LEXICON)))
        .build()
        .analyze(text);
  }

  @Test
  void testTwoSentenceTextYieldsOneExactArcPerTokenInDocumentCoordinates() {
    final Document document = pipeline().analyze(TEXT);

    assertEquals(2, document.get(Layers.SENTENCES).size());
    assertEquals(6, document.get(Layers.TOKENS).size());

    assertEquals(TEXT_ARCS, document.get(DependencyAnnotator.DEPENDENCIES));
  }

  @Test
  void testOneAnnotatorServesConcurrentDocuments() throws Exception {
    final DependencyAnnotator annotator = new DependencyAnnotator(parser);
    final Document[] inputs = {tagged(TEXT), tagged("barks.")};
    final List<Annotation<DependencyArc>> barks = List.of(new Annotation<>(new Span(0, 5),
        new DependencyArc(DependencyArc.ROOT_HEAD, 0, "root")));

    final List<Future<List<Annotation<DependencyArc>>>> results = new ArrayList<>(DOCUMENTS);
    try (ExecutorService executor = Executors.newFixedThreadPool(THREADS)) {
      for (int i = 0; i < DOCUMENTS; i++) {
        final Document input = inputs[i % inputs.length];
        results.add(executor.submit(
            () -> annotator.annotate(input).get(DependencyAnnotator.DEPENDENCIES)));
      }
    }

    for (int i = 0; i < DOCUMENTS; i++) {
      assertEquals(i % inputs.length == 0 ? TEXT_ARCS : barks, results.get(i).get(),
          "document " + i);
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
