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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * Tests glossary matching over per-token values such as lemmas and stems.
 */
public class TokenValueGlossaryMatcherTest {

  /** Splits a registered term on Unicode whitespace and lower-cases each word. */
  private static final Function<String, List<String>> WORDS = term -> {
    final List<String> words = new ArrayList<>();
    for (final String word : StringUtil.splitOnUnicodeWhitespace(term)) {
      words.add(StringUtil.toLowerCase(word));
    }
    return words;
  };

  /**
   * Builds one value annotation per whitespace-separated token of a text.
   *
   * @param text The source text.
   * @param values The value of each token, in text order.
   * @return The annotations, each covering its token in {@code text}.
   */
  private static List<Annotation<String>> tokens(String text, String... values) {
    final List<Annotation<String>> annotations = new ArrayList<>();
    int start = 0;
    for (final String value : values) {
      while (StringUtil.isUnicodeWhitespace(text.charAt(start))) {
        start++;
      }
      int end = start;
      while (end < text.length() && !StringUtil.isUnicodeWhitespace(text.charAt(end))) {
        end++;
      }
      annotations.add(new Annotation<>(new Span(start, end), value));
      start = end;
    }
    return annotations;
  }

  /**
   * Matches an irregular plural through its lemma and reports the source span.
   */
  @Test
  void testLemmaMatchesIrregularPluralWithSourceSpan() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("HW", "computer mouse")), WORDS, false);

    final String text = "two computer mice broke";
    final List<GlossaryMatch> matches =
        matcher.match(tokens(text, "two", "computer", "mouse", "break"));

    Assertions.assertEquals(List.of(new GlossaryMatch(new Span(4, 17), "HW", "computer mouse")),
        matches);
    Assertions.assertEquals("computer mice", matches.get(0).span().getCoveredText(text).toString());
  }

  /**
   * Leaves a phrase unmatched when the token values do not reduce it to the term.
   */
  @Test
  void testSurfaceValuesDoNotMatchInflectedForm() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("HW", "computer mouse")), WORDS, false);

    final String text = "two computer mice";
    Assertions.assertTrue(matcher.match(tokens(text, "two", "computer", "mice")).isEmpty());
  }

  /**
   * Compares values ignoring case when asked to, and exactly otherwise.
   */
  @Test
  void testIgnoreCaseFoldsTermAndTokenValues() {
    final List<GlossaryEntry> glossary = List.of(new GlossaryEntry("CITY", "New York"));
    final Function<String, List<String>> asWritten =
        term -> List.of(StringUtil.splitOnUnicodeWhitespace(term));
    final String text = "NEW YORK";
    final List<Annotation<String>> values = tokens(text, "NEW", "YORK");

    Assertions.assertTrue(
        new TokenValueGlossaryMatcher(glossary, asWritten, false).match(values).isEmpty());
    Assertions.assertEquals(List.of(new GlossaryMatch(new Span(0, 8), "CITY", "New York")),
        new TokenValueGlossaryMatcher(glossary, asWritten, true).match(values));
  }

  /**
   * Skips tokens whose value is blank, so a term matches across them.
   */
  @Test
  void testBlankValuesAreSkipped() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("FOOD", "hot dog")), WORDS, false);

    final String text = "hot , dogs";
    Assertions.assertEquals(List.of(new GlossaryMatch(new Span(0, 10), "FOOD", "hot dog")),
        matcher.match(tokens(text, "hot", " ", "dog")));
  }

  /**
   * Prefers the longest source span, then the first registered entry.
   */
  @Test
  void testOverlapsKeepLongestThenFirstRegistered() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(List.of(
        new GlossaryEntry("A", "dog"),
        new GlossaryEntry("B", "hot dog"),
        new GlossaryEntry("C", "hot dog"),
        new GlossaryEntry("D", "dog stand")), WORDS, false);

    final String text = "hot dogs stand";
    Assertions.assertEquals(List.of(new GlossaryMatch(new Span(0, 8), "B", "hot dog")),
        matcher.match(tokens(text, "hot", "dog", "stand")));
  }

  /**
   * Returns no matches for an empty token list.
   */
  @Test
  void testEmptyTokenListHasNoMatches() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("FOOD", "hot dog")), WORDS, false);
    Assertions.assertEquals(List.of(), matcher.match(List.of()));
  }

  /**
   * Rejects invalid construction arguments with the parameter name.
   */
  @Test
  void testConstructionRejectsInvalidArguments() {
    final List<GlossaryEntry> glossary = List.of(new GlossaryEntry("FOOD", "hot dog"));
    assertRejected("glossary must not be null or empty",
        () -> new TokenValueGlossaryMatcher(null, WORDS, false));
    assertRejected("glossary must not be null or empty",
        () -> new TokenValueGlossaryMatcher(List.of(), WORDS, false));
    assertRejected("glossary must not contain null entries",
        () -> new TokenValueGlossaryMatcher(Arrays.asList(glossary.get(0), null), WORDS, false));
    assertRejected("termValues must not be null",
        () -> new TokenValueGlossaryMatcher(glossary, null, false));
    assertRejected("termValues must give at least one value for \"hot dog\"",
        () -> new TokenValueGlossaryMatcher(glossary, term -> List.of(), false));
    assertRejected("termValues must give at least one value for \"hot dog\"",
        () -> new TokenValueGlossaryMatcher(glossary, term -> null, false));
    assertRejected("termValues must not give a blank value for \"hot dog\"",
        () -> new TokenValueGlossaryMatcher(glossary, term -> Arrays.asList("hot", null), false));
    assertRejected("termValues must not give a blank value for \"hot dog\"",
        () -> new TokenValueGlossaryMatcher(glossary, term -> List.of("hot", " "), false));
  }

  /**
   * Rejects a null list, a null token and tokens out of text order.
   */
  @Test
  void testMatchRejectsInvalidTokens() {
    final TokenValueGlossaryMatcher matcher = new TokenValueGlossaryMatcher(
        List.of(new GlossaryEntry("FOOD", "hot dog")), WORDS, false);
    assertRejected("tokens must not be null", () -> matcher.match(null));
    assertRejected("tokens[1] must not be null",
        () -> matcher.match(Arrays.asList(new Annotation<>(new Span(0, 3), "hot"), null)));
    assertRejected("tokens must be in text order: tokens[1] starts at 0 before 4",
        () -> matcher.match(List.of(new Annotation<>(new Span(4, 8), "dog"),
            new Annotation<>(new Span(0, 3), "hot"))));
  }

  /**
   * Asserts that a call throws {@link IllegalArgumentException} with a message.
   *
   * @param message The expected message.
   * @param call The call to run.
   */
  private static void assertRejected(String message, Runnable call) {
    final IllegalArgumentException e =
        Assertions.assertThrows(IllegalArgumentException.class, call::run);
    Assertions.assertEquals(message, e.getMessage());
  }
}
