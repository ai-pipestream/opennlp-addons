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

import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.Dimension;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.Term;
import opennlp.tools.util.normalizer.TermAnalyzer;

/**
 * Matches glossary terms after {@link TermAnalyzer} token normalization and returns
 * spans in the original text.
 *
 * <p>The analyzer processes both registered terms and input text. An Aho-Corasick
 * automaton compares normalized tokens. With English stemming, {@code hot dog}
 * matches {@code hot dogs}; the result covers the plural source phrase.</p>
 *
 * <p>An optional {@link OffsetAwareNormalizer} processes registered terms and input
 * text before tokenization. The resulting {@link AlignedText} maps matches to source
 * offsets, including after English contraction expansion.</p>
 *
 * <p>Separators between word tokens are ignored during matching. With case normalization
 * and stemming, {@code hot-dogs}, {@code hot, dogs}, and {@code hot. Dogs} all match
 * {@code hot dog}. The result includes the separators. Process individual sentences
 * when matches must not span sentence boundaries. Tokens that normalize to blank are
 * omitted from input matching but rejected in registered terms.</p>
 *
 * <p>Use {@link AhoCorasickGlossaryMatcher} for character matching without tokenization.
 * {@link Dimension#LEMMA} is rejected at construction: lemmas need part-of-speech tags,
 * which {@link TermAnalyzer#analyze(CharSequence)} cannot supply.</p>
 *
 * <p>The automaton is built at construction. Calls share no mutable matching state.
 * Concurrent use requires a thread-safe analyzer and pre-tokenization normalizer.</p>
 *
 * @see <a href="https://doi.org/10.1145/360825.360855">Aho, Corasick (1975): Efficient
 *      string matching: An aid to bibliographic search</a>
 * @see <a href="https://www.unicode.org/reports/tr29/">Unicode Standard Annex #29:
 *      Unicode Text Segmentation</a>
 * @since 3.0.0
 */
public final class TermAnalyzingGlossaryMatcher implements GlossaryMatcher {

  /** The registered entries in registration order; raw hits index into this list. */
  private final List<GlossaryEntry> entries;

  /** The analyzer that tokenizes and normalizes both glossary terms and input text. */
  private final TermAnalyzer analyzer;

  /** Optional whole-text fold applied before tokenization, with source alignment. */
  private final OffsetAwareNormalizer preTokenizerNormalizer;

  /** The automaton over the normalized tokens of every entry, by registration index. */
  private final TokenPhraseAutomaton automaton;

  /**
   * Builds a token-normalized matcher for a glossary.
   *
   * @param glossary The entries to match. Must not be {@code null} or empty, and no
   *                 entry may be {@code null}. When two entries normalize to the same
   *                 token sequence, the one registered first wins.
   * @param analyzer The analyzer that tokenizes and normalizes terms and text. Must
   *                 not be {@code null} and must not configure {@link Dimension#LEMMA}.
   * @throws IllegalArgumentException Thrown if {@code glossary} is {@code null}, empty,
   *         or contains {@code null}, if {@code analyzer} is {@code null} or configures
   *         {@link Dimension#LEMMA}, or if a term yields no word tokens or a blank
   *         normalized token after analysis.
   */
  public TermAnalyzingGlossaryMatcher(Collection<GlossaryEntry> glossary,
      TermAnalyzer analyzer) {
    this(glossary, analyzer, null, false);
  }

  /**
   * Builds a token-normalized matcher with an aligned whole-text fold before tokenization.
   *
   * @param glossary The entries to match. Must not be {@code null} or empty, and no
   *                 entry may be {@code null}. When two entries normalize to the same
   *                 token sequence, the one registered first wins.
   * @param analyzer The analyzer that tokenizes and normalizes terms and text. Must
   *                 not be {@code null} and must not configure {@link Dimension#LEMMA}.
   * @param preTokenizerNormalizer The required whole-text fold applied to registered
   *                 terms and source text before tokenization. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code glossary} is {@code null}, empty,
   *         or contains {@code null}, if {@code analyzer} or
   *         {@code preTokenizerNormalizer} is {@code null}, if the analyzer configures
   *         {@link Dimension#LEMMA}, or if a term yields no word tokens or a blank
   *         normalized token after analysis.
   */
  public TermAnalyzingGlossaryMatcher(Collection<GlossaryEntry> glossary,
      TermAnalyzer analyzer, OffsetAwareNormalizer preTokenizerNormalizer) {
    this(glossary, analyzer, preTokenizerNormalizer, true);
  }

  /**
   * Shared constructor for the identity and pre-tokenization-normalized paths.
   *
   * @param glossary The entries to match.
   * @param analyzer The token analyzer.
   * @param preTokenizerNormalizer The whole-text fold, or {@code null} for identity.
   * @param requirePreTokenizerNormalizer Whether to reject a {@code null} fold.
   * @throws IllegalArgumentException Thrown for an invalid glossary or analyzer, a
   *         required but absent fold, or a term that cannot produce a matchable token.
   */
  private TermAnalyzingGlossaryMatcher(Collection<GlossaryEntry> glossary,
      TermAnalyzer analyzer, OffsetAwareNormalizer preTokenizerNormalizer,
      boolean requirePreTokenizerNormalizer) {
    if (glossary == null || glossary.isEmpty()) {
      throw new IllegalArgumentException("glossary must not be null or empty");
    }
    if (analyzer == null) {
      throw new IllegalArgumentException("analyzer must not be null");
    }
    if (analyzer.dimensions().contains(Dimension.LEMMA)) {
      throw new IllegalArgumentException("analyzer must not configure Dimension.LEMMA:"
          + " lemmas need part-of-speech tags, which analyze(CharSequence) cannot supply");
    }
    if (requirePreTokenizerNormalizer && preTokenizerNormalizer == null) {
      throw new IllegalArgumentException("preTokenizerNormalizer must not be null");
    }
    for (final GlossaryEntry entry : glossary) {
      if (entry == null) {
        throw new IllegalArgumentException("glossary must not contain null entries");
      }
    }
    this.entries = List.copyOf(glossary);
    this.analyzer = analyzer;
    this.preTokenizerNormalizer = preTokenizerNormalizer;
    final List<List<String>> patterns = new ArrayList<>(entries.size());
    for (final GlossaryEntry entry : entries) {
      final List<String> tokens = normalizedTokens(entry.term());
      if (tokens.isEmpty()) {
        throw new IllegalArgumentException(
            "glossary term must yield at least one token after analysis: \""
                + entry.term() + "\"");
      }
      patterns.add(tokens);
    }
    this.automaton = new TokenPhraseAutomaton(patterns);
  }

  /**
   * {@inheritDoc} Matches include the source separators between the first and last tokens.
   */
  @Override
  public List<GlossaryMatch> match(CharSequence text) {
    if (text == null) {
      throw new IllegalArgumentException("text must not be null");
    }
    final AlignedText aligned = preTokenizerNormalizer == null
        ? null : preTokenizerNormalizer.normalizeAligned(text);
    final CharSequence analysisText = aligned == null ? text : aligned.normalized();
    final List<String> values = new ArrayList<>();
    final List<Span> spans = new ArrayList<>();
    for (final Term term : analyzer.analyze(analysisText)) {
      if (term.span() == null) {
        throw new IllegalStateException(
            "TermAnalyzingGlossaryMatcher requires Terms with original spans");
      }
      if (!StringUtil.isUnicodeBlank(term.normalized())) {
        values.add(term.normalized());
        spans.add(aligned == null ? term.span()
            : aligned.toOriginalSpan(term.span().getStart(), term.span().getEnd()));
      }
    }
    return automaton.match(values, spans, entries);
  }

  /**
   * Analyzes a glossary term into its normalized token sequence.
   *
   * @param term The registered surface form.
   * @return The normalized tokens in order. Never {@code null}.
   * @throws IllegalArgumentException Thrown if a registered token normalizes to blank.
   */
  private List<String> normalizedTokens(String term) {
    final CharSequence analysisText = preTokenizerNormalizer == null
        ? term : preTokenizerNormalizer.normalize(term);
    final List<Term> terms = analyzer.analyze(analysisText);
    final List<String> tokens = new ArrayList<>(terms.size());
    for (final Term analyzed : terms) {
      final String normalized = analyzed.normalized();
      if (StringUtil.isUnicodeBlank(normalized)) {
        throw new IllegalArgumentException("glossary term token must not normalize to"
            + " blank: \"" + analyzed.original() + "\" in \"" + term + "\"");
      }
      tokens.add(normalized);
    }
    return tokens;
  }
}
