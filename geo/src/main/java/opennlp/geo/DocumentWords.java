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
 */
final class DocumentWords {

  /** The English possessive ending, after apostrophe folding. */
  private static final String POSSESSIVE = "'s";

  private final List<GazetteerIndex.FoldedWord> words;

  /**
   * Splits and folds a document.
   *
   * @param text The document text. Must not be {@code null}.
   */
  DocumentWords(CharSequence text) {
    this.words = GazetteerIndex.foldWords(text);
  }

  /**
   * Tells whether a code point is a combining mark, which continues a word.
   *
   * @param cp The code point.
   * @return {@code true} for a non-spacing, enclosing, or spacing combining mark.
   */
  static boolean isMark(int cp) {
    final int type = Character.getType(cp);
    return type == Character.NON_SPACING_MARK || type == Character.ENCLOSING_MARK
        || type == Character.COMBINING_SPACING_MARK;
  }

  /**
   * Collects the spans of every run of words that, joined by one space, equals a phrase.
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
        found.add(new Span(words.get(i).span().getStart(), words.get(last).span().getEnd()));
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
      final int rest = phrase.length() - offset;
      if (word.length() == rest + POSSESSIVE.length() && word.endsWith(POSSESSIVE)
          && word.regionMatches(0, phrase, offset, rest)) {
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
