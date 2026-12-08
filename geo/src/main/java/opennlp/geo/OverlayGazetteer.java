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

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.util.ParamChecks;

/**
 * A {@link Gazetteer} composing a base gazetteer with user-supplied changes: additions from a
 * second gazetteer, and {@link Suppression} rules hiding base entries. Consumers see one merged
 * view through the {@link Gazetteer} interface, so every component downstream picks the changes
 * up without knowing they exist.
 *
 * <p>The additions side is any {@link Gazetteer} implementation: a {@link UserGazetteer} loaded
 * from a file, an entry set ingested from a database, or a remote service client. Additions rank
 * first in {@link #lookup(CharSequence)}, before the base candidates; each side keeps its own
 * internal ranking.</p>
 *
 * <p>Suppressions hide entries of the base only, never additions, so a rule plus an addition
 * with the same name replaces a base entry. A suppressed entry is hidden from every query,
 * including {@link #byId(String, String)} and {@link #byRegion(String)}. An addition with the
 * same (source, record id) as a base entry replaces it without a rule: the base copy is hidden
 * from every query like a suppressed entry, even when the addition carries another name or
 * country, so only the addition answers.</p>
 *
 * <p>Instances are immutable and thread-safe when the composed gazetteers are.</p>
 *
 * @since 3.0.0
 */
public final class OverlayGazetteer implements Gazetteer {

  private final Gazetteer base;
  private final Gazetteer additions;
  private final List<Suppression> suppressions;

  /**
   * Initializes the overlay.
   *
   * @param base         The gazetteer being overlaid. Must not be {@code null}.
   * @param additions    The gazetteer whose entries overlay the base, or {@code null} when the
   *                     overlay only suppresses.
   * @param suppressions The rules hiding base entries, possibly empty. Must not be {@code null}
   *                     or contain {@code null} elements.
   * @throws IllegalArgumentException Thrown if {@code base} or {@code suppressions} is
   *     {@code null}, {@code suppressions} contains a {@code null} element, or the overlay would
   *     change nothing because {@code additions} is {@code null} and {@code suppressions} is
   *     empty.
   */
  public OverlayGazetteer(Gazetteer base, Gazetteer additions, List<Suppression> suppressions) {
    ParamChecks.requireNonNullArg(base, "base");
    ParamChecks.requireNonNullArg(suppressions, "suppressions");
    for (final Suppression suppression : suppressions) {
      if (suppression == null) {
        throw new IllegalArgumentException("suppressions must not contain a null element");
      }
    }
    if (additions == null && suppressions.isEmpty()) {
      throw new IllegalArgumentException(
          "An overlay without additions and without suppressions changes nothing; "
              + "use the base gazetteer directly");
    }
    this.base = base;
    this.additions = additions;
    this.suppressions = List.copyOf(suppressions);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Candidates from the additions come first, then the base candidates that are neither
   * suppressed nor replaced by an addition with the same (source, recordId); each side keeps
   * its own documented ranking.</p>
   */
  @Override
  public List<GazetteerEntry> lookup(CharSequence name) throws IOException {
    ParamChecks.requireNonNullArg(name, "name");
    final List<GazetteerEntry> merged = new ArrayList<>();
    if (additions != null) {
      merged.addAll(additions.lookup(name));
    }
    for (final GazetteerEntry entry : base.lookup(name)) {
      if (!hidden(entry)) {
        merged.add(entry);
      }
    }
    return Collections.unmodifiableList(merged);
  }

  /**
   * {@inheritDoc}
   *
   * <p>The additions' matches come before the base's at equal similarity. The base is
   * searched without a limit, so suppressed and replaced base records do not take the place
   * of a match that would otherwise be returned.</p>
   */
  @Override
  public List<GazetteerMatch> lookupFuzzy(CharSequence name, FuzzyMetric metric,
      double minSimilarity, int limit) throws IOException {
    GazetteerIndex.validateFuzzyArguments(name, metric, minSimilarity, limit);
    final List<GazetteerMatch> merged = new ArrayList<>();
    if (additions != null) {
      merged.addAll(additions.lookupFuzzy(name, metric, minSimilarity, limit));
    }
    for (final GazetteerMatch match : base.lookupFuzzy(name, metric, minSimilarity,
        Integer.MAX_VALUE)) {
      if (!hidden(match.entry())) {
        merged.add(match);
      }
    }
    merged.sort(Comparator.comparingDouble(GazetteerMatch::similarity).reversed());
    return List.copyOf(merged.subList(0, Math.min(limit, merged.size())));
  }

  /**
   * {@inheritDoc}
   *
   * <p>The additions are consulted first; a base record is returned only when no suppression
   * matches it.</p>
   */
  @Override
  public Optional<GazetteerEntry> byId(String source, String recordId) throws IOException {
    ParamChecks.requireNonNullArg(source, "source");
    ParamChecks.requireNonNullArg(recordId, "recordId");
    if (additions != null) {
      final Optional<GazetteerEntry> added = additions.byId(source, recordId);
      if (added.isPresent()) {
        return added;
      }
    }
    return base.byId(source, recordId).filter(entry -> !suppressed(entry));
  }

  /**
   * {@inheritDoc}
   *
   * <p>The representative is the more populous of the two sides' representatives, the additions
   * winning ties. When the base's representative is suppressed or replaced the base contributes
   * no candidate at all, because {@link Gazetteer#byRegion(String)} offers no second choice; the
   * additions' representative, when there is one, then stands alone.</p>
   */
  @Override
  public Optional<GazetteerEntry> byRegion(String isoCountryCode) throws IOException {
    final String regionCode = GazetteerIndex.normalizeRegionCode(isoCountryCode);
    Optional<GazetteerEntry> fromBase = base.byRegion(regionCode);
    if (fromBase.isPresent() && hidden(fromBase.get())) {
      fromBase = Optional.empty();
    }
    if (additions == null) {
      return fromBase;
    }
    final Optional<GazetteerEntry> fromAdditions = additions.byRegion(regionCode);
    if (fromAdditions.isEmpty() || fromBase.isEmpty()) {
      return fromAdditions.isPresent() ? fromAdditions : fromBase;
    }
    return fromAdditions.get().population() >= fromBase.get().population()
        ? fromAdditions : fromBase;
  }

  /** {@inheritDoc} */
  @Override
  public Set<String> sources() {
    final Set<String> union = new LinkedHashSet<>();
    if (additions != null) {
      union.addAll(additions.sources());
    }
    union.addAll(base.sources());
    return Collections.unmodifiableSet(union);
  }

  /**
   * Tests whether a base entry is hidden from the merged view: a suppression rule matches it, or
   * the additions carry a record with its (source, record id), which replaces it.
   *
   * @param entry The base entry.
   * @return {@code true} if the entry must not be returned.
   * @throws IOException Thrown if the additions gazetteer fails.
   */
  private boolean hidden(GazetteerEntry entry) throws IOException {
    return suppressed(entry)
        || additions != null && additions.byId(entry.source(), entry.recordId()).isPresent();
  }

  /** {@return {@code true} if any suppression rule matches {@code entry}} */
  private boolean suppressed(GazetteerEntry entry) {
    for (final Suppression suppression : suppressions) {
      if (suppression.matches(entry)) {
        return true;
      }
    }
    return false;
  }
}
