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

package opennlp.tools.money;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.Currency;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.geo.DocumentRegionAnnotator;
import opennlp.tools.geo.RegionVote;

/**
 * Money extraction that resolves ambiguous currency symbols per document: reads the
 * region ballot of {@link DocumentRegionAnnotator}, picks the symbol table for the
 * winning country at annotation time, and provides {@link MoneyAnnotator#MONEY}, so in
 * a document that speaks from Australia {@code $} is identified as {@code AUD}.
 *
 * <p>The extractor of a winning country is {@link CursorMoneyExtractor#forRegion(Locale)}
 * for one of the locales the JDK installs for that country, so the locale decides both
 * the currency of the ambiguous sign and the notation numbers are read in: a document
 * from France reads {@code 3,50 €} as three euros fifty. Only a locale that writes the
 * country's currency as a single currency sign qualifies. The English locale of the
 * country comes first, because a country's minority-language locales often write the
 * currency with a disambiguating prefix, for example the Canadian dollar as
 * {@code CA$}; otherwise the qualifying locale with the smallest language tag wins, so
 * the choice never depends on the order in which the runtime lists its locales. The
 * extractor is cached per country.</p>
 *
 * <p>A document with an empty ballot, a ballot whose lead is below the configured
 * minimum margin, a winning code that {@link Locale#getISOCountries()} does not list, or
 * a winning country without a qualifying locale, such as Switzerland whose franc is
 * written {@code CHF}, uses the default extractor: the default symbol table and the
 * {@code LATIN_US} notation.</p>
 *
 * <p>The annotator is safe to share between threads: the per-country cache is a
 * concurrent map and the extractors themselves hold no per-call state.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class RegionAwareMoneyAnnotator implements DocumentAnnotator {

  /**
   * The minimum margin of the no-argument constructor: every non-empty ballot is
   * decisive, so the top row always picks the symbol table, exact ties included.
   */
  private static final double DEFAULT_MINIMUM_MARGIN = 0.0;

  /** The ISO 3166-1 alpha-2 codes of the JDK; another winning code keeps the default. */
  private static final Set<String> ISO_COUNTRIES = Set.of(Locale.getISOCountries());

  /** Ranks the locales of one country: English first, then by language tag. */
  private static final Comparator<Locale> LOCALE_PREFERENCE =
      Comparator.comparing((Locale locale) -> !Locale.ENGLISH.getLanguage()
          .equals(locale.getLanguage())).thenComparing(Locale::toLanguageTag);

  private final CursorMoneyExtractor defaultExtractor = new CursorMoneyExtractor();
  private final Map<String, CursorMoneyExtractor> byCountry = new ConcurrentHashMap<>();
  private final double minimumMargin;

  /**
   * Initializes the annotator without a decisiveness requirement: the top row of every
   * non-empty ballot picks the symbol table, exact ties included.
   */
  public RegionAwareMoneyAnnotator() {
    this(DEFAULT_MINIMUM_MARGIN);
  }

  /**
   * Initializes the annotator with a decisiveness requirement: the ballot winner picks
   * the symbol table only when its share exceeds the runner-up's share by at least
   * {@code minimumMargin}, as decided by
   * {@link DocumentRegionAnnotator#winner(List, double)}; an indecisive ballot falls
   * back to the default table exactly like an empty one.
   *
   * @param minimumMargin The minimum lead of the top share over the runner-up share.
   *                      Must be in {@code [0, 1]}.
   * @throws IllegalArgumentException Thrown if {@code minimumMargin} is not in
   *         {@code [0, 1]}, including {@code NaN}.
   */
  public RegionAwareMoneyAnnotator(double minimumMargin) {
    if (!(minimumMargin >= 0.0 && minimumMargin <= 1.0)) {
      throw new IllegalArgumentException(
          "minimumMargin must be in [0, 1], got: " + minimumMargin);
    }
    this.minimumMargin = minimumMargin;
  }

  /**
   * {@inheritDoc}
   *
   * @param document The document to annotate. Must not be {@code null} and must carry
   *                 the {@link DocumentRegionAnnotator#REGIONS} layer.
   * @return The document with the {@link MoneyAnnotator#MONEY} layer added. Never
   *         {@code null}.
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null} or the
   *         region layer is absent.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, DocumentRegionAnnotator.REGIONS);
    final List<Annotation<RegionVote>> ballot =
        document.get(DocumentRegionAnnotator.REGIONS);
    final CursorMoneyExtractor extractor =
        DocumentRegionAnnotator.winner(ballot, minimumMargin)
            .map(vote -> extractorFor(vote.countryCode()))
            .orElse(defaultExtractor);
    final List<Annotation<MoneyAmount>> mentions = new ArrayList<>();
    for (final MoneyAmount amount : extractor.extract(document.text())) {
      mentions.add(new Annotation<>(amount.span(), amount));
    }
    return document.with(MoneyAnnotator.MONEY, mentions);
  }

  /**
   * Resolves and caches the extractor for a winning country. A country without a
   * qualifying locale maps to the default extractor, and that outcome is cached too, so
   * the locale scan runs at most once per country.
   *
   * @param countryCode The winning country code. Must not be {@code null}.
   * @return The extractor for the country, or the default one if the code is no ISO
   *         3166-1 alpha-2 code or the country has no qualifying locale. Never
   *         {@code null}.
   */
  private CursorMoneyExtractor extractorFor(String countryCode) {
    if (!ISO_COUNTRIES.contains(countryCode)) {
      return defaultExtractor;
    }
    return byCountry.computeIfAbsent(countryCode, code -> localeOf(code)
        .map(CursorMoneyExtractor::forRegion)
        .orElse(defaultExtractor));
  }

  /**
   * Picks the installed locale of a country that decides its extractor: among the
   * locales whose currency is written as a single currency sign, the first in
   * {@link #LOCALE_PREFERENCE} order.
   *
   * @param countryCode An ISO 3166-1 alpha-2 country code. Must not be {@code null}.
   * @return The locale, or an empty {@link Optional} if no installed locale of the
   *         country qualifies. Never {@code null}.
   */
  private Optional<Locale> localeOf(String countryCode) {
    Locale best = null;
    for (final Locale locale : Locale.getAvailableLocales()) {
      if (countryCode.equals(locale.getCountry())
          && hasResolvableSymbol(locale)
          && (best == null || LOCALE_PREFERENCE.compare(locale, best) < 0)) {
        best = locale;
      }
    }
    return Optional.ofNullable(best);
  }

  /**
   * Reports whether a locale writes its currency as a single currency-sign code point,
   * which is what makes a symbol table override possible. A locale of a country without
   * a currency, such as Antarctica, does not.
   *
   * @param locale A locale whose country is an ISO 3166-1 alpha-2 code. Must not be
   *               {@code null}.
   * @return {@code true} if the locale has a currency written as one currency sign.
   */
  private boolean hasResolvableSymbol(Locale locale) {
    final Currency currency = Currency.getInstance(locale);
    return currency != null && CursorMoneyExtractor.currencySign(currency, locale)
        != CursorMoneyExtractor.NO_CURRENCY_SIGN;
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return Set.of(DocumentRegionAnnotator.REGIONS);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(MoneyAnnotator.MONEY);
  }
}
