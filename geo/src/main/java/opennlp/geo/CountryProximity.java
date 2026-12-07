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
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import opennlp.tools.util.Span;

/**
 * Scores a candidate by how much country evidence near the mention names its country:
 * English country names and flag emoji in the text, and the countries of other mentions'
 * candidates. Evidence is weighed and combined as {@link ProvinceProximity} does.
 *
 * <p>Country names are the English display names of the JDK for every ISO 3166-1 code,
 * folded as gazetteer names are, so case, accents, and the apostrophe style do not
 * matter. Aliases such as {@code USA} do not match.</p>
 */
final class CountryProximity {

  /** The score without country evidence. */
  static final double NEUTRAL = 0.5;

  /** The regional indicator symbol letter A, the first letter of flag emoji. */
  private static final int REGIONAL_INDICATOR_A = 0x1F1E6;

  /** The regional indicator symbol letter Z. */
  private static final int REGIONAL_INDICATOR_Z = 0x1F1FF;

  /** The right single quotation mark, folded to the ASCII apostrophe. */
  private static final char RIGHT_SINGLE_QUOTATION_MARK = '’';

  /** The assigned ISO 3166-1 alpha-2 codes. */
  private static final Set<String> ISO_COUNTRIES = Set.of(Locale.getISOCountries());

  /** Folded English country names mapped to their codes. */
  private static final Map<String, String> NAMES = new HashMap<>();

  /** The most words any country name has. */
  private static final int MAX_WORDS;

  static {
    int maxWords = 1;
    for (final String code : Locale.getISOCountries()) {
      final String name = Locale.of("", code).getDisplayCountry(Locale.ENGLISH);
      final String key = fold(name);
      if (!key.isEmpty() && !name.equals(code)) {
        NAMES.putIfAbsent(key, code);
        maxWords = Math.max(maxWords, words(name).size());
      }
    }
    MAX_WORDS = maxWords;
  }

  private final double decay;

  /**
   * Initializes the scorer.
   *
   * @param decay The gap, in characters, at which the weight of evidence drops to 0.5. At least 1.
   */
  CountryProximity(double decay) {
    this.decay = decay;
  }

  /** {@return the gap at which the weight of evidence drops to 0.5} */
  double decay() {
    return decay;
  }

  /**
   * A piece of country evidence.
   *
   * @param span    The span of the evidence in the text.
   * @param country The ISO 3166-1 alpha-2 code.
   * @param weight  The weight before distance decay.
   */
  record Signal(Span span, String country, double weight) {
  }

  /**
   * Finds the country names and flags of a text. Names are matched longest first over runs
   * of words, where a word is a run of letters, digits, combining marks, and the characters
   * {@code &}, {@code '}, U+2019, and {@code -}.
   *
   * @param text The document text. Must not be {@code null}.
   * @return The signals, each of weight 1: flags first, then names, each left to right.
   */
  List<Signal> textSignals(CharSequence text) {
    final List<Signal> signals = new ArrayList<>();
    for (int i = 0; i < text.length(); ) {
      final int first = Character.codePointAt(text, i);
      final int next = i + Character.charCount(first);
      if (isRegionalIndicator(first) && next < text.length()) {
        final int second = Character.codePointAt(text, next);
        if (isRegionalIndicator(second)) {
          final String code = new String(new char[] {
              (char) ('A' + first - REGIONAL_INDICATOR_A),
              (char) ('A' + second - REGIONAL_INDICATOR_A)});
          final int end = next + Character.charCount(second);
          if (ISO_COUNTRIES.contains(code)) {
            signals.add(new Signal(new Span(i, end), code, 1.0));
          }
          i = end;
          continue;
        }
      }
      i = next;
    }
    final List<Span> words = words(text);
    int i = 0;
    while (i < words.size()) {
      int matched = 0;
      for (int n = Math.min(MAX_WORDS, words.size() - i); n >= 1 && matched == 0; n--) {
        final int start = words.get(i).getStart();
        final int end = words.get(i + n - 1).getEnd();
        final String code = NAMES.get(fold(text.subSequence(start, end)));
        if (code != null) {
          signals.add(new Signal(new Span(start, end), code, 1.0));
          matched = n;
        }
      }
      i += Math.max(1, matched);
    }
    return signals;
  }

  /**
   * Scores a candidate's country.
   *
   * @param mention The mention span.
   * @param country The candidate's ISO 3166-1 alpha-2 code, or {@code null}.
   * @param signals The country evidence.
   * @return The score in {@code [0, 1]}; {@link #NEUTRAL} for a candidate without a
   *     country or without evidence.
   */
  double score(Span mention, String country, Iterable<Signal> signals) {
    if (country == null) {
      return NEUTRAL;
    }
    double matched = 0.0;
    double total = 0.0;
    for (final Signal signal : signals) {
      if (ProvinceProximity.overlaps(signal.span(), mention)) {
        continue;
      }
      final double weight =
          signal.weight() / (1.0 + ProvinceProximity.gap(mention, signal.span()) / decay);
      total += weight;
      if (country.equals(signal.country())) {
        matched += weight;
      }
    }
    return ProvinceProximity.lean(matched, total);
  }

  /**
   * Splits a text into the words country names are matched over.
   *
   * @param text The text.
   * @return The word spans, left to right.
   */
  private static List<Span> words(CharSequence text) {
    final List<Span> words = new ArrayList<>();
    int start = -1;
    int i = 0;
    while (i <= text.length()) {
      final int cp = i < text.length() ? Character.codePointAt(text, i) : -1;
      final boolean inWord = cp >= 0 && (Character.isLetterOrDigit(cp) || cp == '&'
          || cp == '\'' || cp == RIGHT_SINGLE_QUOTATION_MARK || cp == '-'
          || (start >= 0 && DocumentWords.isMark(cp)));
      if (inWord && start < 0) {
        start = i;
      } else if (!inWord && start >= 0) {
        words.add(new Span(start, i));
        start = -1;
      }
      i += cp >= 0 ? Character.charCount(cp) : 1;
    }
    return words;
  }

  /**
   * Folds a country name or phrase: the right single quotation mark becomes the ASCII
   * apostrophe, then the gazetteer folding applies.
   *
   * @param name The name.
   * @return The folded key, possibly empty.
   */
  private static String fold(CharSequence name) {
    return GazetteerIndex.foldKey(name.toString().replace(RIGHT_SINGLE_QUOTATION_MARK, '\''));
  }

  /**
   * Tells whether a code point is a regional indicator symbol letter.
   *
   * @param cp The code point.
   * @return {@code true} for U+1F1E6 to U+1F1FF.
   */
  private static boolean isRegionalIndicator(int cp) {
    return cp >= REGIONAL_INDICATOR_A && cp <= REGIONAL_INDICATOR_Z;
  }
}
