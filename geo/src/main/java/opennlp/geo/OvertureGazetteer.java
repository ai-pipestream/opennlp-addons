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
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;

/**
 * A {@link Gazetteer} over a division table derived from Overture Maps data with the
 * {@code OvertureGenerator} developer tool in the project source tree: one tab-separated row
 * per division with id, primary name, comma-separated alternate names, coordinates,
 * country code, Overture subtype, and population.
 *
 * <p>The upstream <a href="https://docs.overturemaps.org/guides/divisions/">divisions
 * theme</a> is published under the
 * <a href="https://opendatacommons.org/licenses/odbl/1-0/">Open Database License</a>, whose
 * attribution and database share-alike terms follow the derived table. The upstream data uses
 * partitioned Parquet; the developer tool flattens the division features into this plain table,
 * and its output header records the source. Because divisions include countries and regions,
 * not only settlements, a derived table also resolves mentions like {@code Australia} or
 * {@code Bavaria} that place-only gazetteers miss.</p>
 *
 * <p>Lookup matches the primary and every alternate name by the
 * {@linkplain opennlp.geo name matching rule of this package}. An alternate name that folds to
 * nothing, for example one made of punctuation only, is left out of the index because the
 * derived table is not the user's to correct. Candidates are ranked by population descending.
 * Subtypes map coarsely: {@code locality} rows become
 * {@link GazetteerEntry#FEATURE_CLASS_CITY}; the sub-locality subtypes ({@code borough},
 * {@code macrohood}, {@code neighborhood}, {@code microhood}) become
 * {@link GazetteerEntry#FEATURE_CLASS_POI}; every other subtype, countries through local
 * administrative areas, becomes {@link GazetteerEntry#FEATURE_CLASS_ADMIN}.</p>
 *
 * <p>Instances are immutable after loading and safe to share between threads.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class OvertureGazetteer implements Gazetteer {

  /** The dataset identifier this gazetteer scopes its record ids to. */
  public static final String SOURCE = "overture";

  private static final int COLUMNS = 8;

  /** The ASCII tab the derived division format defines between the fields of one row. */
  private static final char FIELD_SEPARATOR = '\t';

  /** The separator between the elements of the alternate-names field. */
  private static final char LIST_SEPARATOR = ',';

  /**
   * The coarse feature classes of the Overture subtypes that are not administrative areas:
   * {@code locality} and the sub-locality subtypes. Every other subtype maps to
   * {@link GazetteerEntry#FEATURE_CLASS_ADMIN}.
   */
  private static final Map<String, String> FEATURE_CLASSES = Map.of(
      "locality", GazetteerEntry.FEATURE_CLASS_CITY,
      "borough", GazetteerEntry.FEATURE_CLASS_POI,
      "macrohood", GazetteerEntry.FEATURE_CLASS_POI,
      "neighborhood", GazetteerEntry.FEATURE_CLASS_POI,
      "microhood", GazetteerEntry.FEATURE_CLASS_POI);

  private final GazetteerIndex index;

  private OvertureGazetteer(GazetteerIndex index) {
    this.index = index;
  }

  /**
   * Loads a derived division table from a file.
   *
   * @param table The tab-separated table. Must not be {@code null}.
   * @return A loaded {@link OvertureGazetteer}. Never {@code null}.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if the table contains no rows or a row is not
   *         in the expected format.
   * @throws IllegalArgumentException Thrown if {@code table} is {@code null}.
   */
  public static OvertureGazetteer load(Path table) throws IOException {
    ParamChecks.requireNonNullArg(table, "table");
    try (InputStream in = Files.newInputStream(table)) {
      return load(in);
    }
  }

  /**
   * Loads a derived division table from a stream.
   *
   * @param in The tab-separated content. Must not be {@code null}. The stream is read
   *           fully but not closed, and a leading byte order mark is ignored. Lines
   *           starting with {@code #} carry the derivation record and are skipped.
   * @return A loaded {@link OvertureGazetteer}. Never {@code null}.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if the content has no rows or a row is not in
   *         the expected format.
   * @throws IllegalArgumentException Thrown if {@code in} is {@code null}.
   */
  public static OvertureGazetteer load(InputStream in) throws IOException {
    ParamChecks.requireNonNullArg(in, "in");
    return new OvertureGazetteer(
        GazetteerIndex.load(in, true, OvertureGazetteer::parseRow,
            GazetteerIndex.UnmatchableAlternates.SKIP));
  }

  /** {@inheritDoc} */
  @Override
  public List<GazetteerEntry> lookup(CharSequence name) {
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
    return Set.of(SOURCE);
  }

  /** Parses one derived row into an entry and includes the line number in format errors. */
  private static GazetteerEntry parseRow(String line, int lineNumber)
      throws InvalidFormatException {
    final TableRow row = new TableRow(line, FIELD_SEPARATOR);
    if (row.columns() != COLUMNS) {
      throw new InvalidFormatException("line " + lineNumber + " has " + row.columns()
          + " columns, expected " + COLUMNS);
    }
    try {
      final String name = row.text(1);
      final Set<String> alternates = new LinkedHashSet<>(row.list(2, LIST_SEPARATOR));
      alternates.remove(name);
      return new GazetteerEntry(SOURCE, row.text(0), name, List.copyOf(alternates),
          row.point(3, 4), row.optional(5), List.of(), row.population(7),
          FEATURE_CLASSES.getOrDefault(row.text(6), GazetteerEntry.FEATURE_CLASS_ADMIN),
          Map.of());
    } catch (IllegalArgumentException e) {
      throw new InvalidFormatException(
          "line " + lineNumber + " is not a derived division row: " + e.getMessage(), e);
    }
  }
}
