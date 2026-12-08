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
import java.util.Optional;
import java.util.Set;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.EmojiFlags;

/**
 * Scores a candidate by how much country evidence near the mention names its country:
 * English country names and flag emoji in the text, and the countries of other mentions'
 * candidates. Evidence is weighed and combined as {@link ProvinceProximity} does.
 *
 * <p>Country names are the English display names of the JDK for every ISO 3166-1 code,
 * matched over the {@link DocumentWords} of the text as region names are, so case,
 * accents, punctuation, the apostrophe style and a following possessive {@code 's} do not
 * matter. Aliases such as {@code USA} do not match.</p>
 */
final class CountryProximity {

  /** The score without country evidence. */
  static final double NEUTRAL = 0.5;

  /** The assigned ISO 3166-1 alpha-2 codes. */
  private static final Set<String> ISO_COUNTRIES = Set.of(Locale.getISOCountries());

  /** Folded English country names mapped to their codes. */
  private static final Map<String, String> NAMES;

  /** The most words any folded country name has. */
  private static final int MAX_WORDS;

  static {
    final Map<String, String> names = new HashMap<>();
    int maxWords = 1;
    for (final String code : Locale.getISOCountries()) {
      final String name = Locale.of("", code).getDisplayCountry(Locale.ENGLISH);
      final String key = GazetteerIndex.foldKey(name);
      if (!key.isEmpty() && !name.equals(code)) {
        names.putIfAbsent(key, code);
        maxWords = Math.max(maxWords, (int) key.chars().filter(c -> c == ' ').count() + 1);
      }
    }
    NAMES = Map.copyOf(names);
    MAX_WORDS = maxWords;
  }

  private final double decay;

  /**
   * Initializes the scorer.
   *
   * @param decay The gap, in code points, at which the weight of evidence drops to 0.5. At
   *              least 1.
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
   * Finds the country names and flags of a text. Names are matched longest first, so
   * {@code Guinea-Bissau} names Guinea-Bissau and not Guinea. A flag is a regional indicator
   * pair of an assigned ISO 3166-1 code. A name or flag inside a longer location mention is
   * part of that mention's name and left out, as {@code Mexico} in {@code New Mexico}.
   *
   * @param words The words of the document text. Must not be {@code null}.
   * @return The signals, each of weight 1, left to right.
   */
  List<Signal> textSignals(DocumentWords words) {
    final List<Signal> signals = new ArrayList<>();
    int i = 0;
    while (i < words.size()) {
      i += addSignalAt(words, i, signals);
    }
    return signals;
  }

  /**
   * Adds the flag or the longest country name that starts at a word, unless it lies inside
   * a longer mention.
   *
   * @param words   The words of the document text.
   * @param first   The index of the word.
   * @param signals The signals found so far.
   * @return The number of words the flag or name spans, or 1 when none starts there.
   */
  private int addSignalAt(DocumentWords words, int first, List<Signal> signals) {
    final String word = words.phrase(first, 1);
    if (EmojiFlags.isFlag(word)) {
      final Optional<String> code = EmojiFlags.isoRegion(word).filter(ISO_COUNTRIES::contains);
      if (code.isPresent()) {
        addUnlessInsideALongerMention(words, words.span(first, first), code.get(), signals);
      }
      return 1;
    }
    for (int n = Math.min(MAX_WORDS, words.size() - first); n >= 1; n--) {
      final String code = countryOf(words, words.phrase(first, n));
      if (code != null) {
        addUnlessInsideALongerMention(words, words.span(first, first + n - 1), code, signals);
        return n;
      }
    }
    return 1;
  }

  /**
   * Adds a text signal of weight 1, unless it lies inside a longer mention.
   *
   * @param words   The words of the document text.
   * @param span    The span of the flag or name.
   * @param country The ISO 3166-1 alpha-2 code it names.
   * @param signals The signals found so far.
   */
  private void addUnlessInsideALongerMention(DocumentWords words, Span span, String country,
      List<Signal> signals) {
    if (!words.insideLongerMention(span)) {
      signals.add(new Signal(span, country, 1.0));
    }
  }

  /**
   * Scores a candidate's country.
   *
   * @param mention The mention span.
   * @param country The candidate's ISO 3166-1 alpha-2 code, or {@code null}.
   * @param signals The country evidence.
   * @param words   The words of the document text, which measure the gaps.
   * @return The score in {@code [0, 1]}; {@link #NEUTRAL} for a candidate without a
   *     country or without evidence.
   */
  double score(Span mention, String country, Iterable<Signal> signals, DocumentWords words) {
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
          signal.weight() / (1.0 + words.gap(mention, signal.span()) / decay);
      total += weight;
      if (country.equals(signal.country())) {
        matched += weight;
      }
    }
    return ProvinceProximity.lean(matched, total);
  }

  /**
   * Finds the country a phrase of the text names, also when its last word carries the
   * English possessive.
   *
   * @param words  The words the phrase comes from.
   * @param phrase The folded phrase.
   * @return The ISO 3166-1 alpha-2 code, or {@code null} when the phrase names no country.
   */
  private String countryOf(DocumentWords words, String phrase) {
    final String code = NAMES.get(phrase);
    if (code != null) {
      return code;
    }
    final String bare = words.withoutPossessive(phrase);
    return bare == null ? null : NAMES.get(bare);
  }
}
