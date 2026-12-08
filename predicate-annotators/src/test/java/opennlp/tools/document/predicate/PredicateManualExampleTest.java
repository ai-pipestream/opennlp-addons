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

package opennlp.tools.document.predicate;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnalyzer;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.tokenize.TokenizerAnnotator;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the code examples of the add-ons manual chapter "Conditional and filter
 * annotators" ({@code predicate-annotators.xml}) and checks the results the chapter
 * states. Each test names the section whose example it runs.
 */
public class PredicateManualExampleTest {

  /** The chapter's example text, 23 characters with token lengths 3, 3, 6, 2, 5. */
  private static final String TEXT = "The dog barks. It naps.";

  /** The chapter's short text, 8 characters. */
  private static final String SHORT_TEXT = "It naps.";

  /** The layer of the custom annotator from the OpenNLP manual. */
  private static final LayerKey<Integer> TOKEN_LENGTHS =
      LayerKey.of("token-lengths", Integer.class);

  /** The chapter's filtered token-length layer. */
  private static final LayerKey<Integer> SELECTED_LENGTHS =
      LayerKey.of("token-lengths-selected", Integer.class);

  /** Lowercased words that keep the span of their original surface text. */
  private static final LayerKey<String> NORMALIZED_WORDS =
      LayerKey.of("normalized-words", String.class);

  /** Normalized words whose original surface begins with an uppercase letter. */
  private static final LayerKey<String> CAPITALIZED_WORDS =
      LayerKey.of("capitalized-words", String.class);

  /** The chapter's document language layer. */
  private static final LayerKey<String> LANGUAGE =
      LayerKey.document("language", String.class);

  /** The chapter's per-document minimum token length. */
  private static final LayerKey<Integer> MIN_LENGTH =
      LayerKey.document("min-token-length", Integer.class);

  /** The whitespace tokenizer step of the chapter's pipelines. */
  private static final DocumentAnnotator TOKENIZER =
      new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE);

  /**
   * The custom annotator of the section "Writing a custom annotator" in the OpenNLP
   * manual, which the chapter reuses: one token length per token.
   */
  private static final class TokenLengthAnnotator implements DocumentAnnotator {

    /** {@inheritDoc} */
    @Override
    public Document annotate(Document document) {
      DocumentAnnotators.requireLayers(document, Layers.TOKENS);
      List<Annotation<String>> tokens = document.get(Layers.TOKENS);
      List<Annotation<Integer>> lengths = new ArrayList<>(tokens.size());
      for (Annotation<String> token : tokens) {
        lengths.add(new Annotation<>(token.span(), token.value().length()));
      }
      return document.with(TOKEN_LENGTHS, lengths);
    }

    /** {@inheritDoc} */
    @Override
    public Set<LayerKey<?>> requires() {
      return Set.of(Layers.TOKENS);
    }

    /** {@inheritDoc} */
    @Override
    public Set<LayerKey<?>> provides() {
      return Set.of(TOKEN_LENGTHS);
    }
  }

  /**
   * {@return the values of one integer layer in layer order}
   *
   * @param document The document.
   * @param layer The layer.
   */
  private static List<Integer> values(Document document, LayerKey<Integer> layer) {
    return document.get(layer).stream().map(Annotation::value).toList();
  }

  /**
   * {@return the chapter's text, tokenized on whitespace and with its token lengths}
   */
  private static Document tokenLengths() {
    return new TokenLengthAnnotator().annotate(TOKENIZER.annotate(Document.of(TEXT)));
  }

  /** Section addons.predicates.layers: the fixture pipeline yields 3, 3, 6, 2, 5. */
  @Test
  void testExampleLayers() {
    DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE))
        .add(new TokenLengthAnnotator())
        .build();
    Document document = analyzer.analyze("The dog barks. It naps.");

    assertEquals(List.of(3, 3, 6, 2, 5), values(document, TOKEN_LENGTHS));
    assertEquals(new Span(0, 3), document.get(TOKEN_LENGTHS).getFirst().span());
  }

  /**
   * Section addons.predicates.conditional: the long text gets its token lengths and the
   * short text gets the layer present and empty.
   */
  @Test
  void testConditionalExample() {
    DocumentAnnotator guarded = new ConditionalAnnotator(
        d -> d.text().length() >= 20, new TokenLengthAnnotator());
    DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE))
        .add(guarded)
        .build();

    assertEquals(List.of(3, 3, 6, 2, 5), values(analyzer.analyze(TEXT), TOKEN_LENGTHS));
    final Document skipped = analyzer.analyze(SHORT_TEXT);
    assertTrue(skipped.layers().contains(TOKEN_LENGTHS));
    assertEquals(List.of(), skipped.get(TOKEN_LENGTHS));
    assertEquals(2, skipped.get(Layers.TOKENS).size(), "the earlier step still ran");
  }

  /**
   * Section addons.predicates.conditional: a skipped step still needs its input layers.
   */
  @Test
  void testSkippedStepStillNeedsItsInputs() {
    DocumentAnnotator guarded = new ConditionalAnnotator(
        d -> d.text().length() >= 20, new TokenLengthAnnotator());
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> guarded.annotate(Document.of(SHORT_TEXT)));
    assertEquals("document lacks the required layer opennlp:tokens<String>", e.getMessage());
  }

  /**
   * Section addons.predicates.branches: the long text selects 6 and 5, the short text
   * selects 2.
   */
  @Test
  void testBranchesExample() {
    DocumentAnnotator selected = new ConditionalAnnotator(
        d -> d.text().length() >= 20,
        new FilterAnnotator<>(TOKEN_LENGTHS, SELECTED_LENGTHS, a -> a.value() >= 5),
        new FilterAnnotator<>(TOKEN_LENGTHS, SELECTED_LENGTHS, a -> a.value() < 5));
    DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE))
        .add(new TokenLengthAnnotator())
        .add(selected)
        .build();

    assertEquals(List.of(6, 5), values(analyzer.analyze(TEXT), SELECTED_LENGTHS));
    assertEquals(List.of(2), values(analyzer.analyze(SHORT_TEXT), SELECTED_LENGTHS));
    assertEquals(Set.of(TOKEN_LENGTHS), selected.requires());
    assertEquals(Set.of(SELECTED_LENGTHS), selected.provides());
  }

  /**
   * Section addons.predicates.filter: the target holds 6 and 5, and the source still holds
   * all five values.
   */
  @Test
  void testFilterExample() {
    DocumentAnnotator filter =
        new FilterAnnotator<>(TOKEN_LENGTHS, SELECTED_LENGTHS, a -> a.value() >= 5);
    final Document document = filter.annotate(tokenLengths());

    assertEquals(List.of(6, 5), values(document, SELECTED_LENGTHS));
    assertEquals(List.of(3, 3, 6, 2, 5), values(document, TOKEN_LENGTHS));
    assertSame(document.get(TOKEN_LENGTHS).get(2), document.get(SELECTED_LENGTHS).getFirst());
  }

  /** Section addons.predicates.filter: the exact message for a missing source layer. */
  @Test
  void testMissingLayerExample() {
    DocumentAnnotator filter =
        new FilterAnnotator<>(TOKEN_LENGTHS, SELECTED_LENGTHS, a -> a.value() >= 5);
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> filter.annotate(Document.of("The dog barks. It naps.")));
    assertEquals("document lacks the required layer token-lengths<Integer>",
        e.getMessage());
  }

  /** Section addons.predicates.filter: the source and target must have the same scope. */
  @Test
  void testScopeRule() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> new FilterAnnotator<>(TOKEN_LENGTHS, MIN_LENGTH, a -> true));
    assertEquals("target must have the same scope as source", e.getMessage());
  }

  /** Section addons.predicates.document: the filter keeps the capitalized word. */
  @Test
  void testDocumentAwareFilterExample() {
    final Document document = Document.of("Alice met bob").with(NORMALIZED_WORDS, List.of(
        new Annotation<>(new Span(0, 5), "alice"),
        new Annotation<>(new Span(6, 9), "met"),
        new Annotation<>(new Span(10, 13), "bob")));
    final Document filtered = capitalizedFilter().annotate(document);

    assertEquals(List.of("alice"),
        filtered.get(CAPITALIZED_WORDS).stream().map(Annotation::value).toList());
  }

  /** {@return capitalization examples with UTF-16 offsets and empty or partial spans} */
  private static Stream<Arguments> capitalizationSpans() {
    return Stream.of(
        Arguments.of("", 0, 0, false),
        Arguments.of("Alice", 0, 0, false),
        Arguments.of("Alice", 5, 5, false),
        Arguments.of("a A", 2, 2, false),
        Arguments.of("Alice", 0, 5, true),
        Arguments.of("alice", 0, 5, false),
        Arguments.of("xAlice", 1, 6, true),
        Arguments.of("𐐀lice", 0, 6, true),
        Arguments.of("𐐨lice", 0, 6, false),
        Arguments.of("𝐀lice", 0, 6, true),
        Arguments.of("𐌰", 0, 2, false),
        Arguments.of("Αλφα", 0, 4, true),
        Arguments.of("ǅuro", 0, 4, false),
        Arguments.of("\u0301Alice", 0, 6, false),
        Arguments.of("𐐀", 0, 1, false),
        Arguments.of("𐐀", 1, 2, false),
        Arguments.of("𐐀", 0, 2, true),
        Arguments.of("\ud801", 0, 1, false),
        Arguments.of("x𐐀", 1, 3, true),
        Arguments.of("😀Alice", 2, 7, true),
        Arguments.of("😀Alice", 0, 2, false));
  }

  /**
   * Section addons.predicates.document: the filter tests the complete first code point
   * inside an annotation.
   *
   * @param text The original document text.
   * @param start The annotation start.
   * @param end The annotation end.
   * @param selected Whether the first code point is uppercase.
   */
  @ParameterizedTest
  @MethodSource("capitalizationSpans")
  void testCapitalizationSpans(String text, int start, int end, boolean selected) {
    final Annotation<String> word = new Annotation<>(new Span(start, end), "normalized");
    final Document document = Document.of(text).with(NORMALIZED_WORDS, List.of(word));
    final Document filtered = capitalizedFilter().annotate(document);

    assertEquals(selected ? List.of(word) : List.of(), filtered.get(CAPITALIZED_WORDS));
    assertEquals(List.of(word), filtered.get(NORMALIZED_WORDS));
    assertEquals(text, filtered.text().toString());
    if (selected) {
      assertSame(word, filtered.get(CAPITALIZED_WORDS).getFirst());
    }
  }

  /** {@return the document-aware capitalization filter shown in the chapter} */
  private DocumentAnnotator capitalizedFilter() {
    DocumentAnnotator capitalized = new FilterAnnotator<>(
        NORMALIZED_WORDS, CAPITALIZED_WORDS,
        (document, word) -> {
          Span span = word.span();
          if (span.length() == 0) {
            return false;
          }
          int initial = Character.codePointAt(document.text(), span.getStart());
          return Character.charCount(initial) <= span.length()
              && Character.isUpperCase(initial);
        });
    return capitalized;
  }

  /**
   * Section addons.predicates.requiring: the language gate requires the language layer,
   * rejects a document without it, and runs only on English documents.
   */
  @Test
  void testRequiringConditionExample() {
    ConditionalAnnotator englishOnly = new ConditionalAnnotator(
        d -> d.get(LANGUAGE).stream().anyMatch(lang -> lang.value().equals("en")),
        new TokenLengthAnnotator())
        .requiring(LANGUAGE);

    assertEquals(List.of(Layers.TOKENS, LANGUAGE), List.copyOf(englishOnly.requires()));
    final Document tokens = TOKENIZER.annotate(Document.of(TEXT));
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> englishOnly.annotate(tokens));
    assertEquals("document lacks the required layer language<String>", e.getMessage());
    assertEquals(List.of(3, 3, 6, 2, 5), values(englishOnly.annotate(
        tokens.with(LANGUAGE, List.of(Annotation.of("en")))), TOKEN_LENGTHS));
    assertEquals(List.of(), values(englishOnly.annotate(
        tokens.with(LANGUAGE, List.of(Annotation.of("de")))), TOKEN_LENGTHS));
  }

  /**
   * Section addons.predicates.requiring: a pipeline without a producer of the minimum is
   * rejected with the filter's description, and a document that carries the minimum
   * keeps 6 and 5.
   */
  @Test
  void testRequiringFilterExample() {
    FilterAnnotator<Integer> longEnough = new FilterAnnotator<>(
        TOKEN_LENGTHS, SELECTED_LENGTHS,
        (document, length) -> document.get(MIN_LENGTH).stream()
            .allMatch(min -> length.value() >= min.value()))
        .requiring(MIN_LENGTH);

    final DocumentAnalyzer.Builder pipeline = DocumentAnalyzer.builder()
        .add(new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE))
        .add(new TokenLengthAnnotator())
        .add(longEnough);
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, pipeline::build);
    assertEquals("annotator FilterAnnotator[source=token-lengths<Integer>, "
        + "target=token-lengths-selected<Integer>] requires layer min-token-length<Integer>, "
        + "which no earlier annotator provides", e.getMessage());

    DocumentAnnotator tokenizer =
        new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE);
    DocumentAnnotator lengths = new TokenLengthAnnotator();
    Document document = Document.of("The dog barks. It naps.")
        .with(MIN_LENGTH, List.of(Annotation.of(5)));
    document = longEnough.annotate(lengths.annotate(tokenizer.annotate(document)));
    assertEquals(List.of(6, 5), values(document, SELECTED_LENGTHS));
  }
}
