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
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiPredicate;
import java.util.function.Predicate;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnalyzer;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.tokenize.TokenizerAnnotator;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests conditional branch selection and annotation filtering.
 */
public class PredicateAnnotatorsTest {

  private static final String LONG_TEXT_PREFIX = "Long lengthy phrase ";
  private static final String SHORT_TEXT_PREFIX = "Short a ";
  private static final String EXCLUDED_CATEGORY = "ads";

  /** The exception a predicate under test throws. */
  private static final IllegalStateException PREDICATE_FAILURE =
      new IllegalStateException("predicate failed");

  /** Word annotations used as filter input. */
  private static final LayerKey<String> WORDS =
      LayerKey.of("test.words", String.class);
  /** Selected word annotations. */
  private static final LayerKey<String> LONG_WORDS =
      LayerKey.of("test.words.long", String.class);
  /** A second input layer used to test branch requirements. */
  private static final LayerKey<String> OTHER_WORDS =
      LayerKey.of("test.words.other", String.class);

  /** A minimal producing annotator: every whitespace token is a word. */
  private static final DocumentAnnotator PRODUCER = new DocumentAnnotator() {
    /** {@inheritDoc} */
    @Override
    public Document annotate(Document document) {
      final CharSequence text = document.text();
      final List<Annotation<String>> words = new ArrayList<>();
      for (final Span span : WhitespaceTokenizer.INSTANCE.tokenizePos(text.toString())) {
        words.add(new Annotation<>(span, span.getCoveredText(text).toString()));
      }
      return document.with(WORDS, words);
    }

    /** {@inheritDoc} */
    @Override
    public Set<LayerKey<?>> provides() {
      return Set.of(WORDS);
    }
  };

  @Test
  void testConditionRunsTheDelegate() {
    final Document document = new ConditionalAnnotator(d -> d.text().length() > 3,
        PRODUCER).annotate(Document.of("two words"));
    assertEquals(2, document.get(WORDS).size());
  }

  @Test
  void testSkippedDelegateStillProvidesItsLayersEmpty() {
    final ConditionalAnnotator guarded =
        new ConditionalAnnotator(d -> false, PRODUCER);
    final Document document = guarded.annotate(Document.of("two words"));
    assertTrue(document.layers().contains(WORDS),
        "a skipped delegate must still provide its layer for downstream requirements");
    assertEquals(List.of(), document.get(WORDS));
    assertEquals(PRODUCER.provides(), guarded.provides());
    assertEquals(PRODUCER.requires(), guarded.requires());
  }

  @Test
  void testSkippedDelegateProvidesEveryOneOfItsLayersEmpty() {
    final LayerKey<String> language = LayerKey.document("test.language", String.class);
    final DocumentAnnotator threeLayers = new DocumentAnnotator() {
      /** {@inheritDoc} */
      @Override
      public Document annotate(Document document) {
        throw new AssertionError("the delegate must not run when the condition fails");
      }

      /** {@inheritDoc} */
      @Override
      public Set<LayerKey<?>> provides() {
        return Set.of(WORDS, LONG_WORDS, language);
      }
    };
    final Document document = new ConditionalAnnotator(d -> false, threeLayers)
        .annotate(Document.of("two words"));
    assertEquals(Set.of(WORDS, LONG_WORDS, language), document.layers());
    assertEquals(List.of(), document.get(WORDS));
    assertEquals(List.of(), document.get(LONG_WORDS));
    assertEquals(List.of(), document.get(language), "a document-scoped layer is added empty too");
  }

  @Test
  void testFilterWritesSurvivorsAndKeepsTheSource() {
    final Document produced = PRODUCER.annotate(Document.of("a lengthy pair of words"));
    final FilterAnnotator<String> filter = new FilterAnnotator<>(WORDS, LONG_WORDS,
        annotation -> annotation.value().length() > 4);
    final Document filtered = filter.annotate(produced);
    assertEquals(5, filtered.get(WORDS).size(), "the source layer must be unchanged");
    assertEquals(List.of("lengthy", "words"),
        filtered.get(LONG_WORDS).stream().map(Annotation::value).toList());
    assertEquals(Set.of(WORDS), filter.requires());
    assertEquals(Set.of(LONG_WORDS), filter.provides());
  }

  @Test
  void testFilterOnAnEmptySourceProvidesAnEmptyTarget() {
    final Document produced = PRODUCER.annotate(Document.of(""));
    final Document filtered = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true)
        .annotate(produced);
    assertTrue(filtered.layers().contains(LONG_WORDS));
    assertEquals(List.of(), filtered.get(LONG_WORDS));
  }

  @Test
  void testFilterFailsLoudWhenTheSourceLayerIsAbsent() {
    final FilterAnnotator<String> filter =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> filter.annotate(Document.of("no words layer")));
    assertEquals("document lacks the required layer test.words<String>", e.getMessage());
  }

  @Test
  void testFilterDeclaresTheLayersItsPredicateReads() {
    final FilterAnnotator<String> filter = new FilterAnnotator<String>(WORDS, LONG_WORDS,
        (document, word) -> !document.get(OTHER_WORDS).isEmpty())
        .requiring(OTHER_WORDS);

    assertEquals(Set.of(WORDS, OTHER_WORDS), filter.requires());
    assertEquals(Set.of(LONG_WORDS), filter.provides());
    final Document produced = PRODUCER.annotate(Document.of("two words"));
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> filter.annotate(produced));
    assertEquals("document lacks the required layer " + OTHER_WORDS, e.getMessage());
    assertEquals(2, filter.annotate(produced.with(OTHER_WORDS,
        List.of(new Annotation<>(new Span(0, 3), "two")))).get(LONG_WORDS).size());
  }

  @Test
  void testConditionDeclaresTheLayersItReads() {
    final ConditionalAnnotator guarded = new ConditionalAnnotator(
        document -> !document.get(OTHER_WORDS).isEmpty(), PRODUCER)
        .requiring(OTHER_WORDS);

    assertEquals(Set.of(OTHER_WORDS), guarded.requires());
    assertEquals(Set.of(WORDS), guarded.provides());
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> guarded.annotate(Document.of("two words")));
    assertEquals("document lacks the required layer " + OTHER_WORDS, e.getMessage());
    assertEquals(List.of(), guarded.annotate(Document.of("two words")
        .with(OTHER_WORDS, List.of())).get(WORDS));
  }

  @Test
  void testRequiringRejectsNullLayers() {
    final FilterAnnotator<String> filter = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final ConditionalAnnotator guarded = new ConditionalAnnotator(d -> true, PRODUCER);

    assertEquals("layers must not be null", assertThrows(IllegalArgumentException.class,
        () -> filter.requiring((LayerKey<?>[]) null)).getMessage());
    assertEquals("layers must not contain null", assertThrows(IllegalArgumentException.class,
        () -> guarded.requiring(OTHER_WORDS, null)).getMessage());
  }

  /**
   * @return Wrappers asked to require a layer they provide, with the expected message.
   */
  private static Stream<Arguments> requiringAProvidedLayer() {
    final DocumentAnnotator allWords = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final DocumentAnnotator noWords = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> false);
    return Stream.of(
        Arguments.of("filter target",
            "layers must not contain the provided layer test.words.long<String>",
            (Executable) () -> new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true)
                .requiring(OTHER_WORDS, LONG_WORDS)),
        Arguments.of("delegate output",
            "layers must not contain the provided layer test.words<String>",
            (Executable) () -> new ConditionalAnnotator(d -> true, PRODUCER).requiring(WORDS)),
        Arguments.of("branch output",
            "layers must not contain the provided layer test.words.long<String>",
            (Executable) () -> new ConditionalAnnotator(d -> true, allWords, noWords)
                .requiring(LONG_WORDS)));
  }

  /**
   * A wrapper that required a layer it provides could never run: the layer would have
   * to be present before the wrapper adds it.
   *
   * @param wrapper The case name.
   * @param expectedMessage The expected exception message.
   * @param call The {@code requiring} call.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("requiringAProvidedLayer")
  void testRequiringRejectsAProvidedLayer(String wrapper, String expectedMessage,
      Executable call) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class, call,
        wrapper);
    assertEquals(expectedMessage, e.getMessage());
  }

  @Test
  void testSkippedConditionalStillRequiresTheDelegateLayers() {
    final DocumentAnnotator guarded = new ConditionalAnnotator(d -> false,
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true));
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> guarded.annotate(Document.of("no words layer")),
        "a skipped delegate's required layers must still be present");
    assertEquals("document lacks the required layer test.words<String>", e.getMessage());
  }

  /**
   * The selected branch of a two-branch conditional adds its layer like any annotator, so
   * a layer that is already present is rejected whichever branch runs.
   *
   * @param condition The value of the condition.
   */
  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void testSelectedBranchCollidesWithAPreExistingProvidedLayer(boolean condition) {
    final Document document = PRODUCER.annotate(Document.of("two words"))
        .with(LONG_WORDS, List.of());
    final ConditionalAnnotator conditional = new ConditionalAnnotator(d -> condition,
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true),
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> false));
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> conditional.annotate(document));
    assertEquals("layer is already present: test.words.long<String>", e.getMessage());
  }

  /**
   * @return Annotators whose predicate throws {@link #PREDICATE_FAILURE}.
   */
  private static Stream<Arguments> failingPredicates() {
    final DocumentAnnotator allWords = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final DocumentAnnotator noWords = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> false);
    return Stream.of(
        Arguments.of("annotation filter", new FilterAnnotator<>(WORDS, LONG_WORDS, a -> {
          throw PREDICATE_FAILURE;
        })),
        Arguments.of("document-aware filter", new FilterAnnotator<>(WORDS, LONG_WORDS,
            (d, a) -> {
              throw PREDICATE_FAILURE;
            })),
        Arguments.of("conditional", new ConditionalAnnotator(d -> {
          throw PREDICATE_FAILURE;
        }, allWords)),
        Arguments.of("conditional with two branches", new ConditionalAnnotator(d -> {
          throw PREDICATE_FAILURE;
        }, allWords, noWords)));
  }

  /**
   * An exception thrown by a predicate reaches the caller unchanged, not wrapped.
   *
   * @param kind The case name.
   * @param annotator The annotator whose predicate throws.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("failingPredicates")
  void testPredicateExceptionsPropagateUnchanged(String kind, DocumentAnnotator annotator) {
    final Document document = PRODUCER.annotate(Document.of("two words"));
    assertSame(PREDICATE_FAILURE, assertThrows(IllegalStateException.class,
        () -> annotator.annotate(document)));
  }

  /**
   * @return Every kind of predicate annotator, with and without extra required layers.
   */
  private static Stream<Arguments> predicateAnnotators() {
    final FilterAnnotator<String> filter = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final ConditionalAnnotator conditional = new ConditionalAnnotator(d -> true, PRODUCER);
    return Stream.of(
        Arguments.of(filter),
        Arguments.of(filter.requiring(OTHER_WORDS)),
        Arguments.of(conditional),
        Arguments.of(conditional.requiring(OTHER_WORDS)),
        Arguments.of(new ConditionalAnnotator(d -> true, filter,
            new FilterAnnotator<>(WORDS, LONG_WORDS, a -> false))));
  }

  /**
   * The layer sets a pipeline validates cannot be changed through the annotator.
   *
   * @param annotator The annotator.
   */
  @ParameterizedTest
  @MethodSource("predicateAnnotators")
  void testLayerSetsAreUnmodifiable(DocumentAnnotator annotator) {
    final LayerKey<String> extra = LayerKey.of("test.extra", String.class);
    assertThrows(UnsupportedOperationException.class, () -> annotator.requires().add(extra));
    assertThrows(UnsupportedOperationException.class, () -> annotator.provides().add(extra));
  }

  @Test
  void testRequiringReturnsACopyAndKeepsEachLayerOnce() {
    final FilterAnnotator<String> filter = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final FilterAnnotator<String> reading = filter.requiring(OTHER_WORDS, WORDS, OTHER_WORDS);
    assertEquals(List.of(WORDS, OTHER_WORDS), List.copyOf(reading.requires()));
    assertEquals(Set.of(WORDS), filter.requires(), "the original filter must not change");
    assertEquals(filter.requires(), filter.requiring().requires());
    assertEquals(filter.provides(), reading.provides());

    final ConditionalAnnotator conditional =
        new ConditionalAnnotator(d -> true, new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true));
    final ConditionalAnnotator guarded = conditional.requiring(OTHER_WORDS).requiring(WORDS);
    assertEquals(List.of(WORDS, OTHER_WORDS), List.copyOf(guarded.requires()));
    assertEquals(Set.of(WORDS), conditional.requires(),
        "the original conditional must not change");
    assertEquals(conditional.provides(), guarded.provides());
  }

  @Test
  void testFilterTestsEachAnnotationOnceInLayerOrder() {
    final Document document = PRODUCER.annotate(Document.of("a lengthy pair of words"));
    final List<Annotation<String>> seen = new ArrayList<>();
    final List<Document> documents = new ArrayList<>();
    new FilterAnnotator<>(WORDS, LONG_WORDS, (d, a) -> {
      documents.add(d);
      seen.add(a);
      return true;
    }).annotate(document);

    assertEquals(document.get(WORDS), seen);
    for (int i = 0; i < seen.size(); i++) {
      assertSame(document.get(WORDS).get(i), seen.get(i));
      assertSame(document, documents.get(i));
    }
  }

  @Test
  void testSkipPathStillCollidesWithAPreExistingProvidedLayer() {
    final Document withWords = PRODUCER.annotate(Document.of("two words"));
    final ConditionalAnnotator guarded = new ConditionalAnnotator(d -> false, PRODUCER);
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> guarded.annotate(withWords),
        "adding the skipped delegate's layer empty must hit the duplicate-layer rejection");
    assertEquals("layer is already present: test.words<String>", e.getMessage());
  }

  @Test
  void testFilterRejectingEveryAnnotationProvidesAnEmptyTarget() {
    final Document produced = PRODUCER.annotate(Document.of("a lengthy pair of words"));
    assertEquals(5, produced.get(WORDS).size());
    final Document filtered = new FilterAnnotator<>(WORDS, LONG_WORDS, a -> false)
        .annotate(produced);
    assertTrue(filtered.layers().contains(LONG_WORDS),
        "an all-rejecting filter must still provide its target layer");
    assertEquals(List.of(), filtered.get(LONG_WORDS));
  }

  @Test
  void testConditionRunsADelegateWithRequirementsWhenItsLayerIsPresent() {
    final DocumentAnnotator guarded = new ConditionalAnnotator(d -> true,
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> a.value().length() > 4));
    final Document document =
        guarded.annotate(PRODUCER.annotate(Document.of("a lengthy pair of words")));
    assertTrue(document.layers().contains(LONG_WORDS), "the delegate must have run");
    assertEquals(List.of("lengthy", "words"),
        document.get(LONG_WORDS).stream().map(Annotation::value).toList());
  }

  @Test
  void testConditionIsTestedExactlyOnceWithTheAnnotatedDocument() {
    final AtomicInteger calls = new AtomicInteger();
    final AtomicReference<Document> seen = new AtomicReference<>();
    final Document document = Document.of("two words");
    new ConditionalAnnotator(d -> {
      calls.incrementAndGet();
      seen.set(d);
      return true;
    }, PRODUCER).annotate(document);
    assertEquals(1, calls.get(), "the condition must be tested once");
    assertSame(document, seen.get(),
        "the condition must see the same document instance passed to annotate");
  }

  @Test
  void testFilterKeepsTheSurvivingAnnotationInstances() {
    final Document produced = PRODUCER.annotate(Document.of("a lengthy pair of words"));
    final List<Annotation<String>> source = produced.get(WORDS);
    final Document filtered =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> a.value().length() > 4)
            .annotate(produced);
    final List<Annotation<String>> matches = filtered.get(LONG_WORDS);
    final List<Annotation<String>> expected =
        source.stream().filter(a -> a.value().length() > 4).toList();
    assertEquals(expected.size(), matches.size());
    for (int i = 0; i < expected.size(); i++) {
      assertSame(expected.get(i), matches.get(i),
          "a match must be the same instance as its source annotation");
    }
  }

  @Test
  void testFilterCanInspectTheOriginalDocumentText() {
    final Document document = Document.of("Alice met bob").with(WORDS, List.of(
        new Annotation<>(new Span(0, 5), "alice"),
        new Annotation<>(new Span(6, 9), "met"),
        new Annotation<>(new Span(10, 13), "bob")));
    final Document filtered = new FilterAnnotator<>(WORDS, LONG_WORDS,
        (source, annotation) -> Character.isUpperCase(
            source.text().charAt(annotation.span().getStart())))
        .annotate(document);

    assertEquals(List.of("alice"),
        filtered.get(LONG_WORDS).stream().map(Annotation::value).toList());
  }

  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void testConditionalRunsTheSelectedBranch(boolean condition) {
    final Document document = PRODUCER.annotate(Document.of("a lengthy pair of words"));
    final DocumentAnnotator longWords =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> a.value().length() > 4);
    final DocumentAnnotator shortWords =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> a.value().length() <= 4);

    final Document result = new ConditionalAnnotator(d -> condition, longWords, shortWords)
        .annotate(document);

    assertEquals(condition ? List.of("lengthy", "words") : List.of("a", "pair", "of"),
        result.get(LONG_WORDS).stream().map(Annotation::value).toList());
  }

  @Test
  void testConditionalDeclaresRequirementsFromBothBranches() {
    final DocumentAnnotator words =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true);
    final DocumentAnnotator otherWords =
        new FilterAnnotator<>(OTHER_WORDS, LONG_WORDS, a -> true);
    final ConditionalAnnotator conditional =
        new ConditionalAnnotator(d -> true, words, otherWords);

    assertEquals(Set.of(WORDS, OTHER_WORDS), conditional.requires());
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> conditional.annotate(PRODUCER.annotate(Document.of("two words"))));
    assertEquals("document lacks the required layer test.words.other<String>",
        error.getMessage());
  }

  @Test
  void testConditionalRejectsBranchesWithDifferentOutputs() {
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> new ConditionalAnnotator(d -> true, PRODUCER,
            new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true)));
    assertEquals("branches must provide the same layers", error.getMessage());
  }

  /**
   * A delegate that declares its layers in a fixed order, as one returning a
   * {@link LinkedHashSet} does, and adds its outputs empty.
   *
   * @param inputs The required layers, in declaration order.
   * @param outputs The provided layers, in declaration order.
   * @return The delegate.
   */
  private static DocumentAnnotator orderedDelegate(List<LayerKey<String>> inputs,
      List<LayerKey<String>> outputs) {
    return new DocumentAnnotator() {
      /** {@inheritDoc} */
      @Override
      public Document annotate(Document document) {
        DocumentAnnotators.requireLayers(document, inputs.toArray(LayerKey<?>[]::new));
        Document result = document;
        for (final LayerKey<String> output : outputs) {
          result = result.with(output, List.of());
        }
        return result;
      }

      /** {@inheritDoc} */
      @Override
      public Set<LayerKey<?>> requires() {
        return Collections.unmodifiableSet(new LinkedHashSet<>(inputs));
      }

      /** {@inheritDoc} */
      @Override
      public Set<LayerKey<?>> provides() {
        return Collections.unmodifiableSet(new LinkedHashSet<>(outputs));
      }
    };
  }

  /**
   * {@return positional string layers with the given ids, in that order}
   *
   * @param ids The layer ids.
   */
  private static List<LayerKey<String>> stringLayers(String... ids) {
    return Stream.of(ids).map(id -> LayerKey.of(id, String.class)).toList();
  }

  /**
   * A conditional reports and adds the delegate's layers in the delegate's order, so the
   * missing layer it names and the layer order of a skipped document do not change from
   * run to run.
   */
  @Test
  void testConditionalKeepsTheDelegateLayerOrder() {
    final List<LayerKey<String>> inputs = stringLayers("sentences", "tokens", "pos", "chunks",
        "lemmas", "entities", "language", "parse");
    final List<LayerKey<String>> outputs = stringLayers("phrases", "heads", "roles", "frames");
    final ConditionalAnnotator guarded =
        new ConditionalAnnotator(d -> false, orderedDelegate(inputs, outputs));

    assertEquals(inputs, List.copyOf(guarded.requires()));
    assertEquals(outputs, List.copyOf(guarded.provides()));
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> guarded.annotate(Document.of("text")));
    assertEquals("document lacks the required layer sentences<String>", e.getMessage());

    Document document = Document.of("text");
    for (final LayerKey<String> input : inputs) {
      document = document.with(input, List.of());
    }
    final List<LayerKey<String>> expected = new ArrayList<>(inputs);
    expected.addAll(outputs);
    assertEquals(expected, List.copyOf(guarded.annotate(document).layers()));
  }

  /**
   * A conditional with two branches requires the true branch's layers first, then the
   * false branch's, then the layers given to {@code requiring}, and provides the layers in
   * the true branch's order.
   */
  @Test
  void testConditionalListsTheTrueBranchLayersFirst() {
    final List<LayerKey<String>> trueInputs = stringLayers("sentences", "tokens", "pos", "chunks");
    final List<LayerKey<String>> falseInputs = stringLayers("lemmas", "entities", "language",
        "parse");
    final List<LayerKey<String>> outputs = stringLayers("phrases", "heads", "roles", "frames");
    final List<LayerKey<String>> falseOrder = new ArrayList<>(falseInputs);
    falseOrder.add(trueInputs.getFirst());
    final ConditionalAnnotator conditional = new ConditionalAnnotator(d -> true,
        orderedDelegate(trueInputs, outputs),
        orderedDelegate(falseOrder, outputs.reversed()))
        .requiring(OTHER_WORDS);

    final List<LayerKey<?>> expected = new ArrayList<>(trueInputs);
    expected.addAll(falseInputs);
    expected.add(OTHER_WORDS);
    assertEquals(expected, List.copyOf(conditional.requires()));
    assertEquals(outputs, List.copyOf(conditional.provides()));
  }

  /**
   * @return Annotators that require a layer no earlier annotator provides, with the
   *         message of the pipeline that rejects them.
   */
  private static Stream<Arguments> unsatisfiedPipelines() {
    final DocumentAnnotator longWords =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> a.value().length() > 4);
    final DocumentAnnotator shortWords =
        new FilterAnnotator<>(WORDS, LONG_WORDS, a -> a.value().length() <= 4);
    return Stream.of(
        Arguments.of(longWords, "annotator FilterAnnotator[source=test.words<String>, "
            + "target=test.words.long<String>] requires layer test.words<String>, "
            + "which no earlier annotator provides"),
        Arguments.of(new ConditionalAnnotator(d -> true,
            new TokenizerAnnotator(WhitespaceTokenizer.INSTANCE)).requiring(OTHER_WORDS),
            "annotator ConditionalAnnotator[delegate=TokenizerAnnotator] requires layer "
            + "test.words.other<String>, which no earlier annotator provides"),
        Arguments.of(new ConditionalAnnotator(d -> true, longWords, shortWords),
            "annotator ConditionalAnnotator[whenTrue=FilterAnnotator[source=test.words<String>, "
            + "target=test.words.long<String>], whenFalse=FilterAnnotator["
            + "source=test.words<String>, target=test.words.long<String>]] requires layer "
            + "test.words<String>, which no earlier annotator provides"));
  }

  /**
   * A pipeline that rejects a predicate annotator names it by its layers and branches.
   *
   * @param annotator The annotator with an unsatisfied requirement.
   * @param expectedMessage The pipeline's rejection message.
   */
  @ParameterizedTest
  @MethodSource("unsatisfiedPipelines")
  void testPipelineErrorsDescribeTheAnnotator(DocumentAnnotator annotator,
      String expectedMessage) {
    final DocumentAnalyzer.Builder pipeline = DocumentAnalyzer.builder().add(annotator);
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, pipeline::build);
    assertEquals(expectedMessage, e.getMessage());
  }

  /**
   * @return Invalid constructor and annotation calls with their expected messages.
   */
  private static Stream<Arguments> contractViolations() {
    return Stream.of(
        Arguments.of("null condition", "condition must not be null",
            (Executable) () -> new ConditionalAnnotator(null, PRODUCER)),
        Arguments.of("null delegate", "delegate must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, null)),
        Arguments.of("null true branch", "whenTrue must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, null, PRODUCER)),
        Arguments.of("null false branch", "whenFalse must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, PRODUCER, null)),
        Arguments.of("null document passed to the conditional", "document must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, PRODUCER).annotate(null)),
        Arguments.of("null source layer", "source must not be null",
            (Executable) () -> new FilterAnnotator<>(null, LONG_WORDS, a -> true)),
        Arguments.of("null target layer", "target must not be null",
            (Executable) () -> new FilterAnnotator<>(WORDS, null, a -> true)),
        Arguments.of("target equal to source", "target must differ from source",
            (Executable) () -> new FilterAnnotator<>(WORDS, WORDS, a -> true)),
        Arguments.of("document-scoped target for a positional source",
            "target must have the same scope as source",
            (Executable) () -> new FilterAnnotator<>(WORDS,
                LayerKey.document("test.words.long", String.class), a -> true)),
        Arguments.of("positional target for a document-scoped source",
            "target must have the same scope as source",
            (Executable) () -> new FilterAnnotator<>(
                LayerKey.document("test.words", String.class), WORDS, a -> true)),
        Arguments.of("null predicate", "keep must not be null",
            (Executable) () -> new FilterAnnotator<>(WORDS, LONG_WORDS,
                (Predicate<Annotation<String>>) null)),
        Arguments.of("null document-aware predicate", "keep must not be null",
            (Executable) () -> new FilterAnnotator<>(WORDS, LONG_WORDS,
                (BiPredicate<Document, Annotation<String>>) null)),
        Arguments.of("null document passed to the filter", "document must not be null",
            (Executable) () -> new FilterAnnotator<>(WORDS, LONG_WORDS, a -> true).annotate(null)));
  }

  /**
   * A delegate whose layer sets break the {@link DocumentAnnotator} contract.
   *
   * @param requires What {@code requires()} returns.
   * @param provides What {@code provides()} returns.
   * @return The delegate, which must never run.
   */
  private static DocumentAnnotator declaring(Set<LayerKey<?>> requires,
      Set<LayerKey<?>> provides) {
    return new DocumentAnnotator() {
      /** {@inheritDoc} */
      @Override
      public Document annotate(Document document) {
        throw new AssertionError("a rejected delegate must not run");
      }

      /** {@inheritDoc} */
      @Override
      public Set<LayerKey<?>> requires() {
        return requires;
      }

      /** {@inheritDoc} */
      @Override
      public Set<LayerKey<?>> provides() {
        return provides;
      }
    };
  }

  /**
   * @return Delegates with a {@code null} layer set or a {@code null} layer, with the
   *         expected messages.
   */
  private static Stream<Arguments> delegateContractViolations() {
    final Set<LayerKey<?>> nullLayer = Collections.singleton(null);
    final Set<LayerKey<?>> words = Set.of(WORDS);
    return Stream.of(
        Arguments.of("delegate requires null", "delegate.requires() must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, declaring(null, words))),
        Arguments.of("delegate provides null", "delegate.provides() must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, declaring(Set.of(), null))),
        Arguments.of("delegate requires a null layer",
            "delegate.requires() must not contain null",
            (Executable) () -> new ConditionalAnnotator(d -> true, declaring(nullLayer, words))),
        Arguments.of("delegate provides a null layer",
            "delegate.provides() must not contain null",
            (Executable) () -> new ConditionalAnnotator(d -> true,
                declaring(Set.of(), nullLayer))),
        Arguments.of("true branch provides null", "whenTrue.provides() must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, declaring(Set.of(), null),
                PRODUCER)),
        Arguments.of("false branch provides a null layer",
            "whenFalse.provides() must not contain null",
            (Executable) () -> new ConditionalAnnotator(d -> true, PRODUCER,
                declaring(Set.of(), nullLayer))),
        Arguments.of("true branch requires a null layer",
            "whenTrue.requires() must not contain null",
            (Executable) () -> new ConditionalAnnotator(d -> true, declaring(nullLayer, words),
                PRODUCER)),
        Arguments.of("false branch requires null", "whenFalse.requires() must not be null",
            (Executable) () -> new ConditionalAnnotator(d -> true, PRODUCER,
                declaring(null, words))));
  }

  /**
   * A conditional checks the layer sets of its delegates when it is built, so a broken
   * delegate fails with a message naming it instead of a {@link NullPointerException}.
   *
   * @param violation The case name.
   * @param expectedMessage The expected exception message.
   * @param call The constructor call.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("delegateContractViolations")
  void testRejectsDelegatesThatBreakTheLayerContract(String violation, String expectedMessage,
      Executable call) {
    final IllegalArgumentException error =
        assertThrows(IllegalArgumentException.class, call, violation);
    assertEquals(expectedMessage, error.getMessage());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("contractViolations")
  void testRejectsContractViolations(String violation, String expectedMessage, Executable call) {
    final IllegalArgumentException error =
        assertThrows(IllegalArgumentException.class, call, violation);
    assertEquals(expectedMessage, error.getMessage());
  }

  /**
   * Filters document-level values without requiring positional spans.
   *
   * @param documentAware Whether the filter function receives the document.
   */
  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void testDocumentScopedFilter(boolean documentAware) {
    final LayerKey<String> categories = LayerKey.document("test.categories", String.class);
    final LayerKey<String> selected = LayerKey.document("test.categories.selected", String.class);
    final List<Annotation<String>> source = List.of(Annotation.of("news"),
        Annotation.of("sports"), Annotation.of(EXCLUDED_CATEGORY));
    final Document document = Document.of("Sports results").with(categories, source);
    final Predicate<Annotation<String>> keep = a -> !a.value().equals(EXCLUDED_CATEGORY);
    final FilterAnnotator<String> filter = documentAware
        ? new FilterAnnotator<>(categories, selected,
            (input, a) -> input.get(categories).contains(a) && keep.test(a))
        : new FilterAnnotator<>(categories, selected, keep);
    final Document result = filter.annotate(document);

    assertEquals(source.subList(0, 2), result.get(selected));
    assertEquals(source, result.get(categories));
    assertSame(source.getFirst(), result.get(selected).getFirst());
    assertSame(source.get(1), result.get(selected).get(1));
  }

  /** {@return filter constructors combined with implicit and explicit false branches} */
  private static Stream<Arguments> wrapperModes() {
    return Stream.of(false, true).flatMap(aware -> Stream.of(false, true)
        .map(explicit -> Arguments.of(aware, explicit)));
  }

  /**
   * Concurrent pipelines retain each document's source text, annotations and selected output.
   *
   * @param documentAware Whether filter predicates receive the document.
   * @param explicitFalse Whether the conditional has an explicit false branch.
   * @throws Exception If a pipeline task fails.
   */
  @ParameterizedTest
  @MethodSource("wrapperModes")
  void testConcurrentPipelines(boolean documentAware, boolean explicitFalse) throws Exception {
    final AtomicInteger conditionCalls = new AtomicInteger();
    final Predicate<Document> condition = document -> {
      conditionCalls.incrementAndGet();
      return document.text().charAt(0) == 'L';
    };
    final DocumentAnnotator longWords = wordFilter(documentAware, true);
    final ConditionalAnnotator conditional = explicitFalse
        ? new ConditionalAnnotator(condition, longWords, wordFilter(documentAware, false))
        : new ConditionalAnnotator(condition, longWords);
    final DocumentAnalyzer analyzer = DocumentAnalyzer.builder().add(PRODUCER)
        .add(conditional).build();
    final List<Callable<Document>> tasks = new ArrayList<>();
    final int taskCount = 200;
    for (int i = 0; i < taskCount; i++) {
      final String text = documentText(i);
      tasks.add(() -> analyzer.analyze(text));
    }

    try (var executor = Executors.newFixedThreadPool(4)) {
      final var results = executor.invokeAll(tasks);
      for (int i = 0; i < results.size(); i++) {
        final Document document = results.get(i).get();
        final boolean longDocument = i % 2 == 0;
        final String text = documentText(i);
        final List<String> expected = longDocument ? List.of("Long", "lengthy", "phrase")
            : explicitFalse ? List.of("a", Integer.toString(i)) : List.of();
        assertEquals(text, document.text().toString());
        assertEquals(expected, document.get(LONG_WORDS).stream().map(Annotation::value).toList());
        assertTrue(document.layers().contains(LONG_WORDS));
        assertEquals(longDocument ? 4 : 3, document.get(WORDS).size());
        for (Annotation<String> annotation : document.get(LONG_WORDS)) {
          assertEquals(annotation.value(), annotation.span().getCoveredText(document.text()).toString());
          assertTrue(document.get(WORDS).stream().anyMatch(source -> source == annotation));
        }
      }
    }
    assertEquals(taskCount, conditionCalls.get());
  }

  /**
   * Creates a word-length filter using the selected constructor.
   *
   * @param documentAware Whether the filter function also checks the original text.
   * @param longWords Whether to select long words instead of short words.
   * @return The filter.
   */
  private FilterAnnotator<String> wordFilter(boolean documentAware, boolean longWords) {
    final Predicate<Annotation<String>> keep = longWords
        ? a -> a.value().length() >= 4 : a -> a.value().length() < 4;
    return documentAware ? new FilterAnnotator<>(WORDS, LONG_WORDS,
        (document, a) -> a.span().getCoveredText(document.text()).toString().equals(a.value())
            && keep.test(a)) : new FilterAnnotator<>(WORDS, LONG_WORDS, keep);
  }

  /**
   * Constructs the document text for a concurrent request.
   *
   * @param index The request index.
   * @return The text selecting the corresponding annotation branch.
   */
  private String documentText(int index) {
    return (index % 2 == 0 ? LONG_TEXT_PREFIX : SHORT_TEXT_PREFIX) + index;
  }
}
