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

package opennlp.tools.noise;

import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.assets.AssetAnnotator;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the listings of the noise scoring chapter, {@code noise.xml}. Each listing in the
 * chapter is the body of one test method here, copied as is, and each method is named
 * after the section that shows it.
 */
public class NoiseManualExampleTest {

  @Test
  void testIntroduction() {
    NoiseScorer scorer = new StructuralNoiseScorer();
    String text = "The scan reads zxkcvbnmsdfg here.";

    List<NoiseSpan> noise = scorer.score(text, List.of());

    assertEquals(1, noise.size());
    assertEquals(NoiseSpan.SEVERITY_GIBBERISH, noise.get(0).severity());
    assertEquals(new Span(15, 27), noise.get(0).span());
    assertEquals(0.5, noise.get(0).score());
  }

  @Test
  void testScoringText() {
    NoiseScorer scorer = new StructuralNoiseScorer();
    String text = "rnodern tirnes and zxkcvbnmsdfg bcdfg";

    List<NoiseSpan> noise = scorer.score(text, List.of());
    List<NoiseSpan> excluded = scorer.score(text, List.of(new Span(19, 31)));

    assertEquals(List.of(new NoiseSpan(new Span(19, 37), NoiseSpan.SEVERITY_GIBBERISH, 0.5)),
        noise);
    assertEquals(List.of(new NoiseSpan(new Span(32, 37), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        excluded);
  }

  @Test
  void testStructuralRules() {
    NoiseScorer scorer = new StructuralNoiseScorer();

    assertEquals(NoiseSpan.SEVERITY_DAMAGED, scorer.score("bcdfg", List.of()).get(0).severity());
    assertEquals(NoiseSpan.SEVERITY_DAMAGED, scorer.score("aaaab", List.of()).get(0).severity());
    assertEquals(NoiseSpan.SEVERITY_DAMAGED, scorer.score("c0mput3r", List.of()).get(0).severity());
    NoiseSpan repeated = scorer.score("xxxxxxxx", List.of()).get(0);
    assertEquals(NoiseSpan.SEVERITY_GIBBERISH, repeated.severity());
    assertEquals(0.75, repeated.score());
    assertEquals(List.of(), scorer.score("strengths rhythms 10000", List.of()));
  }

  @Test
  void testOtherScripts() {
    NoiseScorer scorer = new StructuralNoiseScorer();

    assertEquals(List.of(), scorer.score("Мы встретились в Москве в четверг.", List.of()));
    assertEquals(List.of(), scorer.score("Η Ελλάδα είναι μια όμορφη χώρα.", List.of()));
    assertEquals(List.of(), scorer.score("Strč prst skrz krk.", List.of()));
    assertEquals(List.of(), scorer.score("2024年5月3日我们开会。", List.of()));
    assertEquals(List.of(), scorer.score("გვფრცქვნი", List.of()));
    assertEquals(NoiseSpan.SEVERITY_GIBBERISH, scorer.score("бвгджзк", List.of()).get(0).severity());
    assertEquals(NoiseSpan.SEVERITY_DAMAGED, scorer.score("ب١ت٢ث٣ج٤", List.of()).get(0).severity());
    assertEquals(NoiseSpan.SEVERITY_DAMAGED, scorer.score("ㅋㅋㅋㅋ", List.of()).get(0).severity());
  }

  @Test
  void testMixedAlphabets() {
    NoiseScorer scorer = new StructuralNoiseScorer();
    // A Latin P followed by Cyrillic letters.
    String mixed = "P\u043E\u0441\u0441\u0438\u044F";

    assertEquals(NoiseSpan.SEVERITY_DAMAGED, scorer.score(mixed, List.of()).get(0).severity());
    assertEquals(List.of(), scorer.score("IT-компания TGFβ1 iPhone手机", List.of()));
  }

  @Test
  void testMixedAlphabetsReplacementCharacters() {
    NoiseScorer scorer = new StructuralNoiseScorer();

    List<NoiseSpan> noise = scorer.score("Die Stra\uFFFD\uFFFDe ist lang.", List.of());

    assertEquals(List.of(new NoiseSpan(new Span(4, 11), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        noise);
  }

  @Test
  void testEncodedBinaryData() {
    NoiseScorer scorer = new StructuralNoiseScorer();
    String text = "payload (QWxhZGRpbjpvcGVuIHNlc2FtZQ==).";

    NoiseSpan payload = scorer.score(text, List.of()).get(0);

    assertEquals(NoiseSpan.SEVERITY_BINARYISH, payload.severity());
    assertEquals(new Span(9, 37), payload.span());
    assertEquals(28 / 48.0, payload.score());
    assertEquals(List.of(), scorer.score("AbstractSingletonProxyFactoryBean", List.of()));
  }

  @Test
  void testDictionaryRepairs() {
    Set<String> words = Set.of("modern", "times", "möglich");
    NoiseScorer scorer = new StructuralNoiseScorer(words::contains);
    String text = "rnodern tirnes and zxkcvbnmsdfg";

    List<NoiseSpan> noise = scorer.score(text, List.of());

    assertEquals(2, noise.size());
    assertEquals("misspelled [0..14)", noise.get(0).severity() + " " + noise.get(0).span());
    assertEquals("gibberish [19..31)", noise.get(1).severity() + " " + noise.get(1).span());
    assertEquals(0.9, noise.get(0).score());
    assertEquals(NoiseSpan.SEVERITY_MISSPELLED,
        scorer.score("rnöglich", List.of()).get(0).severity());
    assertEquals(List.of(), scorer.score("Modern Times", List.of()));
  }

  @Test
  void testUrlsAndEmailAddresses() {
    String text = "see https://example.com/aB3dE5fG7hJ9kL1mN3pQ5, "
        + "x9k2m4p7q3@münchen.de or zxkcvbnmsdfg";

    List<NoiseSpan> noise = new StructuralNoiseScorer().score(text, List.of());

    assertEquals(1, noise.size());
    assertEquals("zxkcvbnmsdfg", noise.get(0).span().getCoveredText(text).toString());
  }

  @Test
  void testDocumentStatistics() {
    NoiseStats stats = NoiseStats.of("Buy now!\nBuy now!\nRead the report.\nThanks");
    String printed = stats.lines() + " lines, " + stats.duplicateLineFraction()
        + " repeated, " + stats.terminalPunctuationFraction() + " terminal";

    assertEquals("4 lines, 0.25 repeated, 0.75 terminal", printed);
    assertEquals(8, stats.words());
    assertEquals(31.0 / 8, stats.meanWordLength());
  }

  @Test
  void testDocumentStatisticsOtherScripts() {
    NoiseStats stats = NoiseStats.of("「はい、そうです。」\n„Ja, gern.“\nԲարեւ ձեզ։\nUntitled");

    assertEquals(4, stats.lines());
    assertEquals(0.75, stats.terminalPunctuationFraction());
  }

  @Test
  void testDocumentAnnotations() {
    String text = "The scan contains zxkcvbnmsdfg here.";
    Document document = new AssetAnnotator().annotate(Document.of(text));
    document = new NoiseAnnotator().annotate(document);

    List<Annotation<NoiseSpan>> noise = document.get(NoiseAnnotator.NOISE);
    assertEquals(1, noise.size());
    assertEquals("zxkcvbnmsdfg", noise.get(0).span().getCoveredText(text).toString());
    assertEquals(NoiseSpan.SEVERITY_GIBBERISH, noise.get(0).value().severity());
    assertEquals(List.of(), document.get(AssetAnnotator.ASSETS));
  }

  @Test
  void testDocumentAnnotationsStandalone() {
    Document document = new NoiseAnnotator(new StructuralNoiseScorer(), false)
        .annotate(Document.of("The scan contains zxkcvbnmsdfg here."));
    List<Annotation<NoiseSpan>> noise = document.get(NoiseAnnotator.NOISE);

    assertEquals(1, noise.size());
    assertEquals("zxkcvbnmsdfg", noise.get(0).span().getCoveredText(document.text()).toString());
    assertEquals(NoiseSpan.SEVERITY_GIBBERISH, noise.get(0).value().severity());
  }
}
