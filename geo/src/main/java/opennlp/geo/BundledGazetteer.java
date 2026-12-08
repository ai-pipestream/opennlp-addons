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
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.geo.AttributeValue;
import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.StringUtil;

/**
 * The bundled {@link Gazetteer}: a public-domain populated-places table derived from Natural
 * Earth, shipped in this jar so location lookup works with no download or configuration. The
 * table is parsed once, lazily, on first {@link #getInstance()}. Format errors identify the
 * resource and line of a malformed row. After loading an instance is immutable and
 * thread-safe.
 *
 * <p>Lookup uses the {@linkplain opennlp.geo name matching rule of this package}, so queries
 * match across case, accents, whitespace and hyphenation. The bundled table is pure ASCII:
 * {@code Zürich} finds the row named {@code Zurich}, but a name in a script without an ASCII
 * folding, such as {@code 東京}, finds nothing.</p>
 *
 * <p>{@link #lookup(CharSequence)} returns candidates ordered by population descending, then a
 * feature-class prior ({@link GazetteerEntry#FEATURE_CLASS_CITY} before
 * {@link GazetteerEntry#FEATURE_CLASS_ADMIN} before {@link GazetteerEntry#FEATURE_CLASS_POI}),
 * then source and record id for a deterministic total order. {@link #byRegion(String)} returns
 * the most populous bundled entry for the region. An {@link InMemoryGazetteer} indexes
 * caller-supplied entries the same way, without touching the bundled table or the shared
 * instance.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class BundledGazetteer implements Gazetteer {

  private static final String RESOURCE = "naturalearth-populated-places.txt";

  /** The ASCII semicolon the bundled table format defines between the fields of one row. */
  private static final char FIELD_SEPARATOR = ';';

  /** The separator between the elements of the list fields of the bundled table format. */
  private static final char LIST_SEPARATOR = '|';

  /** The number of semicolon separated fields in one row of the bundled table format. */
  private static final int FIELD_COUNT = 11;

  /** The separator between the key and the value of one attribute pair. */
  private static final char ATTRIBUTE_SEPARATOR = '=';

  private final GazetteerIndex index;

  /**
   * Indexes the given entries. Package-private; callers go through {@link #getInstance()} for
   * the bundled table or {@link InMemoryGazetteer#fromEntries(List)} for their own entries.
   *
   * @throws IllegalArgumentException Thrown if {@code entries} is {@code null}, contains a
   *     {@code null} element, contains two entries with the same (source, recordId), or
   *     contains an entry with a name that folds to an empty match key.
   */
  BundledGazetteer(List<GazetteerEntry> entries) {
    this.index = GazetteerIndex.of(entries);
  }

  /**
   * {@return the shared instance backed by the bundled table} The table is loaded and indexed
   * once, on first access; later calls return the same immutable instance. A missing or
   * malformed bundled resource fails the one-time class initialization, so the error that
   * names the resource (and, for malformed data, the line) surfaces wrapped in a
   * {@link ExceptionInInitializerError} on the first call.
   */
  public static BundledGazetteer getInstance() {
    return Holder.INSTANCE;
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
    return index.sources();
  }

  /**
   * Parses gazetteer rows from a stream of the bundled table format.
   *
   * <p>Row format, eleven semicolon separated fields (documented in the data file header):
   * {@code source;recordId;name;altNames;lat;lon;iso2;containment;population;featureClass;
   * attributes} where altNames and containment are pipe separated lists (possibly empty), iso2
   * and featureClass may be empty for unknown, and attributes is a pipe separated list of
   * {@code key=value} pairs (possibly empty) whose provenance is the row's source. A line
   * starting with {@code #} is a comment; blank lines are skipped; data rows carry no inline
   * comments. Fields are not trimmed.</p>
   *
   * @param in           The table content, read fully as UTF-8 and closed. A leading byte order
   *                     mark is ignored.
   * @param resourceName The name to report in error messages.
   * @return The parsed entries in file order, never {@code null}.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown for any malformed row; the message names
   *     {@code resourceName} and the line number.
   */
  static List<GazetteerEntry> parse(InputStream in, String resourceName) throws IOException {
    final Rows rows = new Rows(resourceName);
    try (InputStream table = in) {
      GazetteerIndex.readDataLines(table, true, rows::add);
    }
    return rows.entries;
  }

  /**
   * Reads and parses the bundled data resource.
   *
   * @return The parsed entries in file order.
   * @throws IllegalStateException Thrown if the bundled data resource is missing.
   * @throws UncheckedIOException Thrown if the resource cannot be read or a row is malformed;
   *     for a malformed row the cause names the resource and line.
   */
  private static List<GazetteerEntry> load() {
    try (InputStream in = BundledGazetteer.class.getResourceAsStream(RESOURCE)) {
      if (in == null) {
        throw new IllegalStateException("Missing gazetteer data resource: " + RESOURCE);
      }
      return parse(in, RESOURCE);
    } catch (IOException e) {
      throw new UncheckedIOException("Unable to load gazetteer data resource " + RESOURCE, e);
    }
  }

  /**
   * Holds the shared instance, initialized on first access to {@link #getInstance()} by the
   * class loader without locking.
   */
  private static final class Holder {
    static final BundledGazetteer INSTANCE = new BundledGazetteer(load());
  }

  /** Collects the entries of one table in the bundled format, naming it in format errors. */
  private static final class Rows {

    private final String resourceName;
    private final List<GazetteerEntry> entries = new ArrayList<>();

    /**
     * Starts an empty collection.
     *
     * @param resourceName The name of the table, reported in error messages.
     */
    private Rows(String resourceName) {
      this.resourceName = resourceName;
    }

    /**
     * Parses one data line into an entry and appends it.
     *
     * @throws InvalidFormatException Thrown if the line is malformed; the message names the
     *     resource and {@code lineNumber}.
     */
    private void add(String line, int lineNumber) throws InvalidFormatException {
      final String[] fields =
          StringUtil.split(line, FIELD_SEPARATOR, GazetteerIndex.KEEP_EMPTY_FIELDS);
      if (fields.length != FIELD_COUNT) {
        throw malformed(lineNumber, line, null);
      }
      try {
        entries.add(new GazetteerEntry(
            fields[0],
            fields[1],
            fields[2],
            list(fields[3]),
            new GeoPoint(Double.parseDouble(fields[4]), Double.parseDouble(fields[5])),
            fields[6].isEmpty() ? null : fields[6],
            list(fields[7]),
            Long.parseLong(fields[8]),
            fields[9].isEmpty() ? null : fields[9],
            attributes(fields[10], fields[0])));
      } catch (IllegalArgumentException e) {
        // Includes NumberFormatException from the numeric fields and the record validations.
        throw malformed(lineNumber, line, e);
      }
    }

    /**
     * Splits a pipe separated list field. An empty field yields an empty list, and empty
     * elements from a leading, trailing, or doubled pipe surface through
     * {@link GazetteerEntry}'s validation.
     *
     * @return The list of field values, never {@code null}.
     */
    private List<String> list(String field) {
      if (field.isEmpty()) {
        return List.of();
      }
      return List.of(StringUtil.split(field, LIST_SEPARATOR, GazetteerIndex.KEEP_EMPTY_FIELDS));
    }

    /**
     * Parses the attributes field of pipe separated {@code key=value} pairs, taking
     * {@code source} as each attribute's provenance.
     *
     * @return The attribute map keyed by attribute name, never {@code null}.
     * @throws IllegalArgumentException Thrown if a pair is not {@code key=value} or a key
     *     repeats.
     */
    private Map<String, AttributeValue> attributes(String field, String source) {
      if (field.isEmpty()) {
        return Map.of();
      }
      final Map<String, AttributeValue> attributes = new LinkedHashMap<>();
      for (final String pair : list(field)) {
        final int equals = pair.indexOf(ATTRIBUTE_SEPARATOR);
        if (equals <= 0 || equals == pair.length() - 1) {
          throw new IllegalArgumentException(
              "Attribute pair must have the form key=value, got: " + pair);
        }
        final String key = pair.substring(0, equals);
        if (attributes.putIfAbsent(key,
            new AttributeValue(pair.substring(equals + 1), source, "")) != null) {
          throw new IllegalArgumentException("Duplicate attribute key: " + key);
        }
      }
      return attributes;
    }

    /**
     * Builds the exception for a malformed row, naming the resource and line and chaining the
     * given cause when present.
     *
     * @return The exception to throw for the malformed row.
     */
    private InvalidFormatException malformed(int lineNumber, String line, Throwable cause) {
      final String message = "Malformed gazetteer data in " + resourceName + " at line "
          + lineNumber + ": " + line;
      return cause == null
          ? new InvalidFormatException(message) : new InvalidFormatException(message, cause);
    }
  }
}
