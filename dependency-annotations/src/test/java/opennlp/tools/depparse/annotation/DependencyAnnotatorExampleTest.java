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

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import opennlp.tools.depparse.DependencyArc;
import opennlp.tools.depparse.DependencyParser;
import opennlp.tools.depparse.DependencySample;
import opennlp.tools.depparse.DependencyTree;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnalyzer;
import opennlp.tools.document.Layers;
import opennlp.tools.postag.POSTagger;
import opennlp.tools.postag.POSTaggerAnnotator;
import opennlp.tools.sentdetect.SentenceDetector;
import opennlp.tools.sentdetect.SentenceDetectorAnnotator;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.tokenize.TokenizerAnnotator;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Runs the examples of the dependency annotation chapter in the add-ons manual. Each
 * test body repeats the chapter's code, then asserts what the chapter states about its
 * result. Rule-based components stand in for the model-based sentence detector,
 * tokenizer and tagger, and the parser is a {@code DependencyParserME} trained to
 * reproduce the two example sentences.
 */
public class DependencyAnnotatorExampleTest {

  private static final Map<String, String> LEXICON = Map.of(
      "Alice", "NNP", "sent", "VBD", "Bob", "NNP", "a", "DT", "message", "NN",
      "read", "VBD", "it", "PRP");

  private static final SentenceDetector sentenceDetector =
      TestPipelineComponents.PERIOD_SPLITTER;

  private static final Tokenizer tokenizer = TestPipelineComponents.WORD_TOKENIZER;

  private static final POSTagger tagger = TestPipelineComponents.lexiconTagger(LEXICON);

  private static DependencyParser parser;

  @BeforeAll
  static void trainParser() throws IOException {
    parser = TestPipelineComponents.trainParser(List.of(
        new DependencySample(
            new String[] {"Alice", "sent", "Bob", "a", "message"},
            new String[] {"NNP", "VBD", "NNP", "DT", "NN"},
            DependencyTree.of(new int[] {1, DependencyArc.ROOT_HEAD, 1, 4, 1},
                new String[] {"nsubj", "root", "iobj", "det", "obj"})),
        new DependencySample(
            new String[] {"Bob", "read", "it"},
            new String[] {"NNP", "VBD", "PRP"},
            DependencyTree.of(new int[] {1, DependencyArc.ROOT_HEAD, 1},
                new String[] {"nsubj", "root", "obj"}))));
  }

  private static DocumentAnalyzer analyzer() {
    return DocumentAnalyzer.builder()
        .add(new SentenceDetectorAnnotator(sentenceDetector))
        .add(new TokenizerAnnotator(tokenizer))
        .add(new POSTaggerAnnotator(tagger))
        .add(new DependencyAnnotator(parser))
        .build();
  }

  @Test
  void testAnnotatingADocument() {
    DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new SentenceDetectorAnnotator(sentenceDetector))
        .add(new TokenizerAnnotator(tokenizer))
        .add(new POSTaggerAnnotator(tagger))
        .add(new DependencyAnnotator(parser))
        .build();

    Document document = analyzer.analyze("Alice sent Bob a message.");
    List<Annotation<DependencyArc>> arcs =
        document.get(DependencyAnnotator.DEPENDENCIES);

    Annotation<DependencyArc> bob = arcs.get(2);
    CharSequence original =
        bob.span().getCoveredText(document.text()); // "Bob"
    Annotation<String> head =
        document.get(Layers.TOKENS).get(bob.value().head()); // "sent"

    assertEquals("Bob", original.toString());
    assertEquals(new Span(11, 14), bob.span());
    assertEquals("iobj", bob.value().relation());
    assertEquals("sent", head.value());
    assertEquals(5, arcs.size());
  }

  @Test
  void testReadingTheDependencyLayer() {
    final DocumentAnalyzer analyzer = analyzer();

    Document document =
        analyzer.analyze("Alice sent Bob a message. Bob read it.");
    List<Annotation<String>> tokens = document.get(Layers.TOKENS);
    List<Annotation<DependencyArc>> arcs =
        document.get(DependencyAnnotator.DEPENDENCIES);
    List<String> relations = new ArrayList<>();
    for (Annotation<DependencyArc> arc : arcs) {
      DependencyArc value = arc.value();
      String head = value.head() == DependencyArc.ROOT_HEAD
          ? "ROOT" : tokens.get(value.head()).value();
      relations.add(value.relation() + "(" + head + ", "
          + tokens.get(value.dependent()).value() + ")");
    }

    assertEquals(List.of("nsubj(sent, Alice)", "root(ROOT, sent)", "iobj(sent, Bob)",
        "det(message, a)", "obj(sent, message)", "nsubj(read, Bob)", "root(ROOT, read)",
        "obj(read, it)"), relations);
    assertEquals(new DependencyArc(6, 5, "nsubj"), arcs.get(5).value());
  }

  @Test
  void testPipelineWithoutATaggerFailsAtBuildTime() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () ->
        DocumentAnalyzer.builder()
            .add(new SentenceDetectorAnnotator(sentenceDetector))
            .add(new TokenizerAnnotator(tokenizer))
            .add(new DependencyAnnotator(parser))
            .build());
    assertEquals("annotator DependencyAnnotator requires layer opennlp:pos<String>, "
        + "which no earlier annotator provides", e.getMessage());
  }
}
