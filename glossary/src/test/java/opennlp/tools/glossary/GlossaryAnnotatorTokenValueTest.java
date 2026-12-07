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

package opennlp.tools.glossary;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.Function;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.lemmatizer.DictionaryLemmatizer;
import opennlp.tools.lemmatizer.LemmatizerAnnotator;
import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.stemmer.StemmerAnnotator;
import opennlp.tools.stemmer.snowball.SnowballStemmer;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/** Tests glossary annotation over a lemma or stem layer. */
public class GlossaryAnnotatorTokenValueTest {

  /** The tokens of {@link #MICE}, each with its span. */
  private static final List<Annotation<String>> MICE_TOKENS = List.of(
      new Annotation<>(new Span(0, 3), "Two"),
      new Annotation<>(new Span(4, 12), "computer"),
      new Annotation<>(new Span(13, 17), "mice"));

  /** A sentence with an irregular plural. */
  private static final String MICE = "Two computer mice";

  /** Splits a registered term on Unicode whitespace and lower-cases each word. */
  private static final Function<String, List<String>> WORDS = term -> {
    final List<String> words = new ArrayList<>();
    for (final String word : StringUtil.splitOnUnicodeWhitespace(term)) {
      words.add(StringUtil.toLowerCase(word));
    }
    return words;
  };

  /**
   * Builds an annotator that matches {@code computer mouse} on the lemma layer.
   *
   * @return The annotator.
   */
  private static GlossaryAnnotator lemmaAnnotator() {
    return new GlossaryAnnotator(new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("HW", "computer mouse")), WORDS, false),
        LemmatizerAnnotator.LEMMAS);
  }

  /**
   * Matches an irregular plural through the lemmas a lemmatizer adds to the document.
   *
   * @throws IOException Thrown if the in-memory dictionary cannot be read.
   */
  @Test
  void testMatchesLemmaLayerFromLemmatizer() throws IOException {
    final DictionaryLemmatizer lemmatizer = new DictionaryLemmatizer(new ByteArrayInputStream(
        "two\tCD\ttwo\ncomputer\tNN\tcomputer\nmice\tNNS\tmouse\n"
            .getBytes(StandardCharsets.UTF_8)));
    final Document tagged = Document.of(MICE)
        .with(Layers.SENTENCES, List.of(new Annotation<>(new Span(0, 17), MICE)))
        .with(Layers.TOKENS, MICE_TOKENS)
        .with(Layers.POS_TAGS, List.of(new Annotation<>(new Span(0, 3), "CD"),
            new Annotation<>(new Span(4, 12), "NN"),
            new Annotation<>(new Span(13, 17), "NNS")));

    final Document document =
        lemmaAnnotator().annotate(new LemmatizerAnnotator(lemmatizer).annotate(tagged));

    Assertions.assertEquals(List.of(new Annotation<>(new Span(4, 17),
        new GlossaryMatch(new Span(4, 17), "HW", "computer mouse"))),
        document.get(GlossaryAnnotator.GLOSSARY));
  }

  /**
   * Matches plural and inflected forms through the stems a stemmer adds to the document,
   * analyzing the registered term with the same stemmer.
   */
  @Test
  void testMatchesStemLayerFromStemmer() {
    final Stemmer stemmer = new SnowballStemmer(SnowballStemmer.ALGORITHM.ENGLISH);
    final Function<String, List<String>> stems = term -> {
      final List<String> values = new ArrayList<>();
      for (final String word : WORDS.apply(term)) {
        values.add(stemmer.stem(word).toString());
      }
      return values;
    };
    final GlossaryAnnotator annotator = new GlossaryAnnotator(new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("FOOD", "hot dog")), stems, true), StemmerAnnotator.STEMS);
    final String text = "Hot dogs";
    final Document tokens = Document.of(text).with(Layers.TOKENS, List.of(
        new Annotation<>(new Span(0, 3), "Hot"), new Annotation<>(new Span(4, 8), "dogs")));

    final Document document = annotator.annotate(new StemmerAnnotator(stemmer).annotate(tokens));

    Assertions.assertEquals(List.of(new Annotation<>(new Span(0, 8),
        new GlossaryMatch(new Span(0, 8), "FOOD", "hot dog"))),
        document.get(GlossaryAnnotator.GLOSSARY));
  }

  /** Declares the value layer as input. */
  @Test
  void testRequiresValueLayer() {
    final GlossaryAnnotator annotator = lemmaAnnotator();
    Assertions.assertEquals(Set.of(LemmatizerAnnotator.LEMMAS), annotator.requires());
    Assertions.assertEquals(Set.of(GlossaryAnnotator.GLOSSARY), annotator.provides());
  }

  /** Rejects a document without the value layer, naming the layer. */
  @Test
  void testRejectsDocumentWithoutValueLayer() {
    final Document tokens = Document.of(MICE).with(Layers.TOKENS, MICE_TOKENS);
    final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
        () -> lemmaAnnotator().annotate(tokens));
    Assertions.assertEquals("document lacks the required layer " + LemmatizerAnnotator.LEMMAS,
        e.getMessage());
  }

  /** Rejects a null matcher or value layer. */
  @Test
  void testRejectsNullArguments() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("HW", "computer mouse")), WORDS, false);
    final IllegalArgumentException noMatcher = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new GlossaryAnnotator(null, LemmatizerAnnotator.LEMMAS));
    Assertions.assertEquals("matcher must not be null", noMatcher.getMessage());
    final IllegalArgumentException noLayer = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new GlossaryAnnotator(matcher, null));
    Assertions.assertEquals("valueLayer must not be null", noLayer.getMessage());
  }

  /** Names the annotator by its simple class name, as core annotators do. */
  @Test
  void testToStringNamesTheAnnotator() {
    Assertions.assertEquals("GlossaryAnnotator", lemmaAnnotator().toString());
  }
}
