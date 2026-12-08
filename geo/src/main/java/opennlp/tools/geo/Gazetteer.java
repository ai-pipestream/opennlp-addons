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

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Set;

import opennlp.tools.util.ParamChecks;

/**
 * Name, identifier, and region lookup over a set of place records. A bundled table, a downloaded
 * dataset, an ingested database, and a remote service client are all implementations of this one
 * interface; each record's {@link GazetteerEntry#source() source} tag says where it came from.
 *
 * <p>Name matching semantics (case and accent folding, tokenization) are not fixed here and must
 * be documented by the implementation. Thread safety is implementation specific.</p>
 *
 * @since 3.0.0
 */
public interface Gazetteer {

  /**
   * Finds candidate entries whose canonical or alternate name matches, best-effort ranked (the
   * most plausible candidate first, by whatever ranking the implementation documents).
   *
   * @param name The place name to look up. Must not be {@code null}.
   * @return The matching entries, never {@code null}; empty when nothing matches.
   * @throws IllegalArgumentException Thrown if {@code name} is {@code null}.
   * @throws IOException Thrown if a backing store or remote service fails. An in-memory
   *     implementation never throws it.
   */
  List<GazetteerEntry> lookup(CharSequence name) throws IOException;

  /**
   * Finds candidate entries with a name equal or close to the query, for misspelled or
   * variant names. The query and the names are folded as {@link #lookup(CharSequence)} folds
   * them, then compared with {@code metric}.
   *
   * <p>The default finds exact matches only: the first {@code limit} entries of
   * {@link #lookup(CharSequence)}, each with similarity 1. A gazetteer that can search for
   * near names overrides it.</p>
   *
   * @param name          The place name to look up. Must not be {@code null}.
   * @param metric        The similarity between a folded query and a folded name. Must not
   *                      be {@code null}.
   * @param minSimilarity The lowest similarity a match may have, in {@code [0, 1]}; 1 means
   *                      exact matches only.
   * @param limit         The most matches to return. Must be positive.
   * @return At most {@code limit} matches, each entry once at the similarity of its closest
   *     name, by similarity descending and then in the order {@link #lookup(CharSequence)}
   *     ranks candidates; never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code name} or {@code metric} is {@code null},
   *     {@code minSimilarity} is not in {@code [0, 1]}, or {@code limit} is not positive.
   * @throws IOException Thrown if a backing store or remote service fails. An in-memory
   *     implementation never throws it.
   */
  default List<GazetteerMatch> lookupFuzzy(CharSequence name, FuzzyMetric metric,
      double minSimilarity, int limit) throws IOException {
    ParamChecks.requireNonNullArg(name, "name");
    ParamChecks.requireNonNullArg(metric, "metric");
    if (!(minSimilarity >= 0.0 && minSimilarity <= 1.0)) {
      throw new IllegalArgumentException("minSimilarity must be in [0, 1], got: " + minSimilarity);
    }
    ParamChecks.requirePositive(limit, "limit");
    final List<GazetteerEntry> exact = lookup(name);
    final List<GazetteerMatch> matches = new ArrayList<>(Math.min(limit, exact.size()));
    for (int i = 0; i < exact.size() && i < limit; i++) {
      matches.add(new GazetteerMatch(exact.get(i), 1.0));
    }
    return List.copyOf(matches);
  }

  /**
   * Finds the entry with a source-scoped identifier.
   *
   * @param source   The dataset identifier the record identifier is scoped to. Must not be
   *                 {@code null}.
   * @param recordId The record identifier within that dataset. Must not be {@code null}.
   * @return The entry, or empty when this gazetteer has no such record.
   * @throws IllegalArgumentException Thrown if {@code source} or {@code recordId} is {@code null}.
   * @throws IOException Thrown if a backing store or remote service fails. An in-memory
   *     implementation never throws it.
   */
  Optional<GazetteerEntry> byId(String source, String recordId) throws IOException;

  /**
   * Finds a representative entry for an
   * <a href="https://www.iso.org/iso-3166-country-codes.html">ISO 3166-1</a> alpha-2 region code.
   *
   * @param isoCountryCode The ISO 3166-1 alpha-2 code, two ASCII letters of either case. Must
   *                       not be {@code null}.
   * @return A representative entry for the region (which entry represents a region is the
   *     implementation's documented choice, for example the capital or the most populous record),
   *     or empty when the code is well-formed but the region is unknown to this gazetteer.
   * @throws IllegalArgumentException Thrown if {@code isoCountryCode} is {@code null} or is not
   *     two ASCII letters.
   * @throws IOException Thrown if a backing store or remote service fails. An in-memory
   *     implementation never throws it.
   */
  Optional<GazetteerEntry> byRegion(String isoCountryCode) throws IOException;

  /**
   * {@return the dataset identifiers this gazetteer serves; never {@code null}} The set may be
   * empty when the gazetteer contains no entries. Every {@link GazetteerEntry#source()} returned
   * by the other methods is a member of this set.
   */
  Set<String> sources();
}
