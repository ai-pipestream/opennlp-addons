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

package opennlp.tools.geo;

import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;
import opennlp.tools.util.normalizer.InvisibleCharSequenceNormalizer;
import opennlp.tools.util.normalizer.QuoteCharSequenceNormalizer;
import opennlp.tools.util.normalizer.Term;
import opennlp.tools.util.normalizer.TermAnalyzer;

/**
 * The English country names of the JDK locale data, mapped to their ISO 3166-1 alpha-2
 * codes, for recognizing a location mention that names a country.
 *
 * <p>A mention and a name match when their keys are equal. The key follows the rule the
 * gazetteers of {@code opennlp.geo} apply to place names: the
 * <a href="https://unicode.org/reports/tr29/">UAX&#160;#29</a> word tokens of the text,
 * each normalized to NFKC, full case folded, accent folded, with typographic and modifier
 * apostrophes folded to the ASCII apostrophe and invisible format characters removed,
 * joined by one space. So {@code Cote d'Ivoire} matches the CLDR name
 * {@code Côte d’Ivoire}, and {@code St Kitts & Nevis} matches {@code St. Kitts & Nevis}.
 * Aliases such as {@code USA} or {@code UK} are not names of the table and do not
 * match.</p>
 *
 * <p>Instances are immutable and thread-safe.</p>
 */
@ThreadSafe
final class CountryNames {

  private final TermAnalyzer fold =
      TermAnalyzer.builder().nfkc().fullCaseFold().accentFold().build();
  private final CharSequenceNormalizer quotes = QuoteCharSequenceNormalizer.getInstance();
  private final CharSequenceNormalizer invisibles =
      InvisibleCharSequenceNormalizer.getInstance();
  private final Map<String, String> codesByKey;

  /**
   * Builds the table from the codes of {@link Locale#getISOCountries()} and their English
   * display names. A code for which the JDK has no distinct display name is skipped
   * rather than mapped to itself. When two names fold to the same key, the code listed
   * first keeps it.
   */
  CountryNames() {
    final Map<String, String> codes = new HashMap<>();
    for (final String code : Locale.getISOCountries()) {
      final String name = Locale.of("", code).getDisplayCountry(Locale.ENGLISH);
      if (!name.isEmpty() && !name.equals(code)) {
        codes.putIfAbsent(key(name), code);
      }
    }
    this.codesByKey = Map.copyOf(codes);
  }

  /**
   * Looks up the country a mention names.
   *
   * @param mention The mention text. Must not be {@code null}.
   * @return The ISO 3166-1 alpha-2 code of the named country, or {@code null} if the
   *         mention names no country.
   */
  String countryCode(CharSequence mention) {
    return codesByKey.get(key(mention));
  }

  /**
   * Folds a name or a mention to its key.
   *
   * @param name The text to fold. Must not be {@code null}.
   * @return The key, empty when the text has no word token. Never {@code null}.
   */
  private String key(CharSequence name) {
    final StringBuilder key = new StringBuilder(name.length());
    for (final Term term : fold.analyze(name)) {
      if (!key.isEmpty()) {
        key.append(' ');
      }
      key.append(invisibles.normalize(quotes.normalize(term.normalized())));
    }
    return key.toString();
  }
}
