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

import java.util.List;
import java.util.Optional;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.util.ParamChecks;

/**
 * A {@link Gazetteer} over caller-supplied entries held in memory, indexed and ranked by the
 * one matching rule of this module's gazetteers (names and queries folded through NFC, case
 * fold, accent fold and UAX&#160;#29 word tokens; candidates ordered by the population prior),
 * so place records from any origin, for example a database or a remote service, behave like
 * the {@link BundledGazetteer} without a file format in between.
 *
 * <p>The bundled table is never loaded and the shared
 * {@link BundledGazetteer#getInstance()} instance is not affected, so callers can build
 * any number of independent gazetteers over their own place records.</p>
 *
 * <p>Instances are immutable and safe to share between threads.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class InMemoryGazetteer implements Gazetteer {

  private final GazetteerIndex index;

  private InMemoryGazetteer(List<GazetteerEntry> entries) {
    this.index = GazetteerIndex.of(entries);
  }

  /**
   * Creates a gazetteer over the given entries.
   *
   * @param entries The entries to index. Must not be {@code null} or contain {@code null}
   *                elements.
   * @return A new immutable, thread-safe gazetteer over the given entries.
   * @throws IllegalArgumentException Thrown if {@code entries} is {@code null}, contains a
   *     {@code null} element, contains two entries with the same (source, recordId), or
   *     contains an entry with a name that folds to an empty match key.
   */
  public static InMemoryGazetteer fromEntries(List<GazetteerEntry> entries) {
    return new InMemoryGazetteer(entries);
  }

  /** {@inheritDoc} */
  @Override
  public List<GazetteerEntry> lookup(CharSequence name) {
    ParamChecks.requireNonNullArg(name, "name");
    return index.lookup(name);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Names within the metric's reach of the query are scored one by one, so the cost grows
   * with the number of names of similar length.</p>
   */
  @Override
  public List<GazetteerMatch> lookupFuzzy(CharSequence name, FuzzyMetric metric,
      double minSimilarity, int limit) {
    return index.lookupFuzzy(name, metric, minSimilarity, limit);
  }

  /** {@inheritDoc} */
  @Override
  public Optional<GazetteerEntry> byId(String source, String recordId) {
    ParamChecks.requireNonNullArg(source, "source");
    ParamChecks.requireNonNullArg(recordId, "recordId");
    return index.byId(source, recordId);
  }

  /** {@inheritDoc} */
  @Override
  public Optional<GazetteerEntry> byRegion(String isoCountryCode) {
    return index.byRegion(isoCountryCode);
  }

  /** {@inheritDoc} */
  @Override
  public Set<String> sources() {
    return index.sources();
  }
}
