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

package opennlp.tools.pii;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * Reports configured terms, such as project code names, customer names or internal host
 * names, as mentions of one caller-chosen type.
 *
 * <p>A term is reported where it does not split a word of the text. Letters, digits and
 * combining marks form words; a combining mark belongs to the character before it, and a
 * Han ideograph or a Hiragana character is a word of its own, as in the default word
 * boundaries of <a href="https://www.unicode.org/reports/tr29/">Unicode Standard Annex
 * #29</a>. So {@code Bluebird} is not found in {@code Bluebirds}, a Devanagari term is
 * not found at the start of a longer word, and a name is found in Chinese or Japanese text
 * written without spaces. A term that starts or ends with punctuation, such as
 * {@code @example.com}, matches next to a word at that edge. Thai and other scripts whose
 * words need a dictionary to find are matched only where the term is delimited.</p>
 *
 * <p>Where terms overlap, the leftmost match wins, then the longest; matches do not
 * overlap. Each mention's {@link PiiMention#normalized() normalized value} is the term as
 * configured.</p>
 *
 * <p>Matching is case-sensitive by default. When ignoring case, terms and text are
 * lower-cased code point by code point, independent of the locale; this mapping keeps
 * the UTF-16 length, so mention spans stay on the offsets of the original text.</p>
 *
 * <p>Instances are immutable and safe to share between threads.</p>
 *
 * @since 3.0.0
 */
public final class DenyListPiiExtractor implements PiiExtractor {

  private final String type;
  private final boolean ignoreCase;
  private final Node root = new Node();

  /** A trie node over UTF-16 units. */
  private static final class Node {
    private final Map<Character, Node> next = new HashMap<>();
    private String term;
  }

  /**
   * Initializes a case-sensitive deny list.
   *
   * @param type The type of the reported mentions. Must not be {@code null} or blank.
   * @param terms The terms to report, for example from
   *              {@link PiiTermList#read(java.io.Reader)}. Must not be {@code null} or
   *              empty or contain blank terms.
   * @throws IllegalArgumentException Thrown if {@code type} is blank, or {@code terms} is
   *         {@code null}, empty, or contains a {@code null} or blank term.
   */
  public DenyListPiiExtractor(String type, Collection<String> terms) {
    this(type, terms, false);
  }

  /**
   * Initializes a deny list.
   *
   * @param type The type of the reported mentions. Must not be {@code null} or blank.
   * @param terms The terms to report. Must not be {@code null} or empty or contain blank
   *              terms.
   * @param ignoreCase {@code true} to match regardless of case.
   * @throws IllegalArgumentException Thrown if {@code type} is blank, or {@code terms} is
   *         {@code null}, empty, or contains a {@code null} or blank term.
   */
  public DenyListPiiExtractor(String type, Collection<String> terms, boolean ignoreCase) {
    this.type = ParamChecks.requireNonBlank(type, "type");
    ParamChecks.requireNonEmpty(terms, "terms");
    this.ignoreCase = ignoreCase;
    for (final String term : terms) {
      ParamChecks.requireNonBlank(term, "term");
      add(term);
    }
  }

  /**
   * Adds a term to the trie under its folded key. Of terms with the same key, the first
   * added stays the reported value.
   *
   * @param term The term as configured.
   */
  private void add(String term) {
    final String key = fold(term);
    Node node = root;
    for (int i = 0; i < key.length(); i++) {
      node = node.next.computeIfAbsent(key.charAt(i), c -> new Node());
    }
    if (node.term == null) {
      node.term = term;
    }
  }

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  @Override
  public List<PiiMention> extract(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final String scanned = fold(text);
    final List<PiiMention> mentions = new ArrayList<>();
    int i = 0;
    while (i < scanned.length()) {
      final int end = Boundaries.isWordBoundary(text, i) ? longestMatchEnd(scanned, text, i) : -1;
      if (end > i) {
        mentions.add(new PiiMention(new Span(i, end), type,
            termEndingAt(scanned, i, end)));
        i = end;
      } else {
        i += Character.charCount(Character.codePointAt(scanned, i));
      }
    }
    return mentions;
  }

  /**
   * Finds the longest term that starts at an offset and ends on a word boundary.
   *
   * @param scanned The folded text.
   * @param text The original text, for word boundaries.
   * @param start The start offset, on a word boundary.
   * @return The exclusive end of the longest match, or {@code -1} if no term matches.
   */
  private int longestMatchEnd(String scanned, CharSequence text, int start) {
    Node node = root;
    int best = -1;
    for (int p = start; p < scanned.length(); p++) {
      node = node.next.get(scanned.charAt(p));
      if (node == null) {
        break;
      }
      if (node.term != null && Boundaries.isWordBoundary(text, p + 1)) {
        best = p + 1;
      }
    }
    return best;
  }

  /**
   * Returns the configured term for a match found by
   * {@link #longestMatchEnd(String, CharSequence, int)}.
   *
   * @param scanned The folded text.
   * @param start The match start.
   * @param end The exclusive match end.
   * @return The term as configured.
   */
  private String termEndingAt(String scanned, int start, int end) {
    Node node = root;
    for (int p = start; p < end; p++) {
      node = node.next.get(scanned.charAt(p));
    }
    return node.term;
  }

  /**
   * Folds a value for matching. Lower-casing is per code point and keeps the UTF-16
   * length, so offsets in the folded text are offsets in the original.
   *
   * @param value The value.
   * @return The lower-cased value when case is ignored, otherwise the value itself.
   */
  private String fold(CharSequence value) {
    return ignoreCase ? StringUtil.toLowerCase(value) : value.toString();
  }
}
