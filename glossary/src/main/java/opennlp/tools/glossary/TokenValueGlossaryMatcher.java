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
import java.util.Collection;
import java.util.List;
import java.util.function.Function;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.document.Annotation;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * Matches glossary terms against per-token values, such as the lemmas or stems of a
 * document's tokens, and returns spans in the original text.
 *
 * <p>A lemmatizer reduces irregular forms that no stemmer reaches: with a lemma layer,
 * {@code computer mouse} matches {@code computer mice}, and the match covers the source
 * text {@code computer mice}. Each token is one {@link Annotation} whose span locates the
 * token in the source text and whose value is the token's lemma, stem or other
 * normalized form, as the {@code LemmatizerAnnotator} and {@code StemmerAnnotator} layers
 * hold them. A registered term is turned into values by the caller's function, which
 * must analyze terms as the document's values were analyzed: tokenize the term, then
 * lemmatize or stem each word with the same tool.</p>
 *
 * <p>Tokens whose value is blank are skipped, so a term can match across them. Lemmatizers
 * that mark an unknown word with a placeholder value, such as {@code O}, give that
 * placeholder to the matcher as the token's value. Separators between matched tokens are
 * not compared; a match runs from the start of its first token to the end of its last.
 * Overlapping matches are resolved by earliest start, longest source span, greatest token
 * count, then registration order, as {@link TermAnalyzingGlossaryMatcher} resolves them.</p>
 *
 * <p>Use {@link TermAnalyzingGlossaryMatcher} to tokenize and normalize raw text inside
 * the matcher, and {@link AhoCorasickGlossaryMatcher} for character matching. The
 * automaton is built at construction and never changes.</p>
 *
 * @see GlossaryAnnotator#GlossaryAnnotator(TokenValueGlossaryMatcher,
 *      opennlp.tools.document.LayerKey)
 * @since 3.0.0
 */
@ThreadSafe
public final class TokenValueGlossaryMatcher {

  /** The name of the token list argument in messages. */
  private static final String TOKENS = "tokens";

  /** The registered entries in registration order. */
  private final List<GlossaryEntry> entries;

  /** Whether term values and token values are compared after case folding. */
  private final boolean ignoreCase;

  /** The automaton over the values of every entry, by registration index. */
  private final TokenPhraseAutomaton automaton;

  /**
   * Builds a matcher over token values.
   *
   * @param glossary The entries to match. Must not be {@code null} or empty, and no entry
   *                 may be {@code null}. When two entries give the same values, the one
   *                 registered first wins.
   * @param termValues Turns a registered term into the values its tokens must have, in
   *                   order. Must not be {@code null}. Called once per entry, during
   *                   construction only.
   * @param ignoreCase Whether values are compared after {@link StringUtil#toLowerCase}.
   * @throws IllegalArgumentException Thrown if {@code glossary} is {@code null}, empty or
   *         contains {@code null}, if {@code termValues} is {@code null}, or if it gives no
   *         value, or a {@code null} or blank value, for a term.
   */
  public TokenValueGlossaryMatcher(Collection<GlossaryEntry> glossary,
      Function<String, List<String>> termValues, boolean ignoreCase) {
    ParamChecks.requireNonEmpty(glossary, "glossary");
    for (final GlossaryEntry entry : glossary) {
      if (entry == null) {
        throw new IllegalArgumentException("glossary must not contain null entries");
      }
    }
    ParamChecks.requireNonNullArg(termValues, "termValues");
    this.entries = List.copyOf(glossary);
    this.ignoreCase = ignoreCase;
    final List<List<String>> patterns = new ArrayList<>(entries.size());
    for (final GlossaryEntry entry : entries) {
      final List<String> values = termValues.apply(entry.term());
      if (values == null || values.isEmpty()) {
        throw new IllegalArgumentException(
            "termValues must give at least one value for \"" + entry.term() + "\"");
      }
      final List<String> pattern = new ArrayList<>(values.size());
      for (final String value : values) {
        if (StringUtil.isUnicodeBlank(value)) {
          throw new IllegalArgumentException(
              "termValues must not give a blank value for \"" + entry.term() + "\"");
        }
        pattern.add(fold(value));
      }
      patterns.add(pattern);
    }
    this.automaton = new TokenPhraseAutomaton(patterns);
  }

  /**
   * Finds all glossary hits in a token sequence.
   *
   * @param tokens The tokens in text order, each with its source span and its value.
   *               Must not be {@code null} or contain {@code null}. A token may not
   *               start before the token preceding it.
   * @return The hits in text order, non-overlapping according to
   *         {@link Span#intersects(Span)}. Never {@code null}; empty when no registered
   *         term occurs.
   * @throws IllegalArgumentException Thrown if {@code tokens} is {@code null}, contains
   *         {@code null}, or is not in text order.
   */
  public List<GlossaryMatch> match(List<Annotation<String>> tokens) {
    ParamChecks.requireNonNullArg(tokens, TOKENS);
    final List<String> values = new ArrayList<>(tokens.size());
    final List<Span> spans = new ArrayList<>(tokens.size());
    int previousStart = 0;
    for (int i = 0; i < tokens.size(); i++) {
      final Annotation<String> token = tokens.get(i);
      if (token == null) {
        throw new IllegalArgumentException(TOKENS + "[" + i + "] must not be null");
      }
      final int start = token.span().getStart();
      if (start < previousStart) {
        throw new IllegalArgumentException(TOKENS + " must be in text order: " + TOKENS
            + "[" + i + "] starts at " + start + " before " + previousStart);
      }
      previousStart = start;
      if (!StringUtil.isUnicodeBlank(token.value())) {
        values.add(fold(token.value()));
        spans.add(token.span());
      }
    }
    return automaton.match(values, spans, entries);
  }

  /**
   * Folds a value for comparison.
   *
   * @param value A term or token value.
   * @return The value, lower-cased when the matcher ignores case.
   */
  private String fold(String value) {
    return ignoreCase ? StringUtil.toLowerCase(value) : value;
  }
}
