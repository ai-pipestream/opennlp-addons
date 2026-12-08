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

package opennlp.geo;

import java.util.ArrayList;
import java.util.List;

import opennlp.tools.util.Span;

/**
 * The words of a document, each folded as a gazetteer name is, with its span: the text a
 * region name of a candidate's containment is matched against. The words are the
 * <a href="https://unicode.org/reports/tr29/">UAX&#160;#29</a> word tokens of
 * {@link GazetteerIndex#foldWords(CharSequence)}, so a name matches the text wherever it
 * would match as a gazetteer query: across punctuation and any whitespace, with an
 * apostrophe inside a word, and in scripts written without spaces, where the tokens are
 * single characters or syllables. The last word may carry the English possessive
 * {@code 's}, so {@code Texas's} is an occurrence of {@code Texas}.
 *
 * <p>A phrase that lies inside a longer location mention is part of that mention's name,
 * as {@code Mexico} in {@code New Mexico}, and is not an occurrence.</p>
 */
final class DocumentWords {

  /** The English possessive ending, after apostrophe folding. */
  private static final String POSSESSIVE = "'s";

  private final List<GazetteerIndex.FoldedWord> words;
  private final List<Span> mentions;
  /** The number of code points before each UTF-16 index of the text, and in all of it. */
  private final int[] codePointsBefore;

  /**
   * Splits and folds a document.
   *
   * @param text     The document text. Must not be {@code null}.
   * @param mentions The location mentions of the text. Must not be {@code null}.
   */
  DocumentWords(CharSequence text, List<Span> mentions) {
    this.words = GazetteerIndex.foldWords(text);
    this.mentions = mentions;
    this.codePointsBefore = new int[text.length() + 1];
    int count = 0;
    int i = 0;
    while (i < text.length()) {
      final int width = Character.charCount(Character.codePointAt(text, i));
      for (int k = i; k < i + width; k++) {
        codePointsBefore[k] = count;
      }
      count++;
      i += width;
    }
    codePointsBefore[text.length()] = count;
  }

  /**
   * Counts the code points between two spans of the text, so a supplementary character
   * counts once.
   *
   * @param a The first span.
   * @param b The second span.
   * @return The gap, 0 for touching or overlapping spans.
   */
  int gap(Span a, Span b) {
    return Math.max(0, Math.max(codePointsBefore[b.getStart()] - codePointsBefore[a.getEnd()],
        codePointsBefore[a.getStart()] - codePointsBefore[b.getEnd()]));
  }

  /** {@return the number of words} */
  int size() {
    return words.size();
  }

  /**
   * Joins the keys of consecutive words.
   *
   * @param first The index of the first word.
   * @param count The number of words, at least 1 and at most {@link #size()} less
   *              {@code first}.
   * @return The keys joined by one space.
   */
  String phrase(int first, int count) {
    final StringBuilder phrase = new StringBuilder(words.get(first).key());
    for (int k = first + 1; k < first + count; k++) {
      phrase.append(' ').append(words.get(k).key());
    }
    return phrase.toString();
  }

  /**
   * Spans a run of words.
   *
   * @param first The index of the first word.
   * @param last  The index of the last word, at least {@code first}.
   * @return The span from the start of the first word to the end of the last.
   */
  Span span(int first, int last) {
    return new Span(words.get(first).span().getStart(), words.get(last).span().getEnd());
  }

  /**
   * Removes the English possessive from the last word of a phrase.
   *
   * @param phrase A folded phrase.
   * @return The phrase without the trailing {@code 's}, or {@code null} when the phrase
   *     does not end with one or is nothing else.
   */
  String withoutPossessive(String phrase) {
    return phrase.length() > POSSESSIVE.length() && phrase.endsWith(POSSESSIVE)
        ? phrase.substring(0, phrase.length() - POSSESSIVE.length()) : null;
  }

  /**
   * Tells whether a span lies inside a location mention that is longer than the span.
   *
   * @param span The span of a phrase.
   * @return {@code true} if the phrase is part of a longer mention's name.
   */
  boolean insideLongerMention(Span span) {
    for (final Span mention : mentions) {
      if (mention.contains(span) && mention.length() > span.length()) {
        return true;
      }
    }
    return false;
  }

  /**
   * Collects the spans of every run of words that, joined by one space, equals a phrase,
   * leaving out the runs inside a longer mention.
   *
   * @param phrase A folded phrase. Must not be {@code null}.
   * @return The spans of its occurrences, left to right.
   */
  List<Span> occurrences(String phrase) {
    final List<Span> found = new ArrayList<>();
    if (phrase.isEmpty()) {
      return found;
    }
    for (int i = 0; i < words.size(); i++) {
      final int last = joinsTo(i, phrase);
      if (last >= 0) {
        final Span occurrence = span(i, last);
        if (!insideLongerMention(occurrence)) {
          found.add(occurrence);
        }
      }
    }
    return found;
  }

  /**
   * Matches a phrase against the words from a given one on.
   *
   * @param first  The index of the first word.
   * @param phrase The folded phrase.
   * @return The index of the last word of the match, or -1 when the words do not join to
   *     the phrase.
   */
  private int joinsTo(int first, String phrase) {
    int offset = 0;
    for (int k = first; k < words.size(); k++) {
      if (k > first) {
        if (offset >= phrase.length() || phrase.charAt(offset) != ' ') {
          return -1;
        }
        offset++;
      }
      final String word = words.get(k).key();
      final String bare = withoutPossessive(word);
      if (bare != null && bare.length() == phrase.length() - offset
          && phrase.startsWith(bare, offset)) {
        return k;
      }
      if (!phrase.startsWith(word, offset)) {
        return -1;
      }
      offset += word.length();
      if (offset == phrase.length()) {
        return k;
      }
    }
    return -1;
  }
}
