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
import opennlp.tools.geo.GeoBoundingBox;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * A {@link Gazetteer} over a user-authored tab-separated file, so places a public dataset does
 * not know, for example customer sites or internal facility names, take part in geocoding and
 * everything downstream of it. Typically composed with a base gazetteer through an
 * {@link OverlayGazetteer}.
 *
 * <p>One row per place, columns tab-separated in this order, where trailing columns may be
 * omitted and an empty column means absent:</p>
 *
 * <ol>
 *   <li>record id, unique within the file</li>
 *   <li>canonical name</li>
 *   <li>alternate names, separated by {@code |}</li>
 *   <li>latitude in decimal degrees</li>
 *   <li>longitude in decimal degrees</li>
 *   <li><a href="https://www.iso.org/iso-3166-country-codes.html">ISO 3166-1</a> alpha-2
 *       country code</li>
 *   <li>feature class, conventionally one of the {@code FEATURE_CLASS_*} constants on
 *       {@link GazetteerEntry}</li>
 *   <li>population</li>
 *   <li>bounding box as {@code west,south,east,north} in decimal degrees, the axis order of
 *       <a href="https://datatracker.ietf.org/doc/html/rfc7946#section-5">RFC 7946,
 *       section 5</a></li>
 *   <li>administrative containment chain, outermost first, separated by {@code |}</li>
 *   <li>further columns: one {@code key=value} attribute each; an empty column holds none</li>
 * </ol>
 *
 * <p>A row needs either both coordinates or a bounding box; with only a bounding box the point
 * location becomes the box's {@link GeoBoundingBox#center() center}. Free-text metadata such as
 * a postal address belongs in an attribute column; it is stored as provided and is not parsed or
 * matched. Lines whose first character is {@code #} and blank lines are skipped. The file is
 * read as UTF-8, ignoring a leading byte order mark. Names containing a tab or {@code |} are not
 * representable in this format.</p>
 *
 * <p>Lookup matches the canonical and alternate names by the
 * {@linkplain opennlp.geo name matching rule of this package}. A canonical or alternate name
 * that folds to nothing, for example one made of punctuation only, fails the load with its line
 * number: the file is hand-written, so the author can correct it. Candidates are ranked like the
 * other loaders of this package, by population descending with the feature-class prior on ties.
 * Instances are immutable after loading and safe to share between threads.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class UserGazetteer implements Gazetteer {

  /** The ASCII tab this file format defines between the fields of one row. */
  private static final char FIELD_SEPARATOR = '\t';

  /** The separator between the elements of the alternate-names and containment fields. */
  private static final char LIST_SEPARATOR = '|';

  /** The separator between the edges of the bounding-box field. */
  private static final char BOX_SEPARATOR = ',';

  /** The separator between an attribute key and its value. */
  private static final char ATTRIBUTE_SEPARATOR = '=';

  /** The number of edges in the bounding-box field. */
  private static final int BOX_EDGES = 4;

  /** The zero-based column of the first attribute; every later column holds one too. */
  private static final int FIRST_ATTRIBUTE_COLUMN = 10;

  /** The most columns of a suppression rule: name, country code and feature class. */
  private static final int SUPPRESSION_COLUMNS = 3;

  private final String source;
  private final GazetteerIndex index;

  private UserGazetteer(String source, GazetteerIndex index) {
    this.source = source;
    this.index = index;
  }

  /**
   * Loads a user gazetteer from a file.
   *
   * @param table  The tab-separated table. Must not be {@code null}.
   * @param source The dataset identifier the loaded records are scoped to, for example
   *               {@code customer}. Must not be {@code null} or blank.
   * @return A loaded {@link UserGazetteer}. Never {@code null}.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if the table contains no rows, a row is not in
   *         the documented format, or a record id repeats.
   * @throws IllegalArgumentException Thrown if an argument violates its constraint.
   */
  public static UserGazetteer load(Path table, String source) throws IOException {
    ParamChecks.requireNonNullArg(table, "table");
    ParamChecks.requireNonBlank(source, "source");
    try (InputStream in = Files.newInputStream(table)) {
      return load(in, source);
    }
  }

  /**
   * Loads a user gazetteer from a stream.
   *
   * @param in     The tab-separated content. Must not be {@code null}. The stream is read fully
   *               but not closed, and a leading byte order mark is ignored.
   * @param source The dataset identifier the loaded records are scoped to, for example
   *               {@code customer}. Must not be {@code null} or blank.
   * @return A loaded {@link UserGazetteer}. Never {@code null}.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if the content contains no rows, a row is not
   *         in the documented format, or a record id repeats.
   * @throws IllegalArgumentException Thrown if an argument violates its constraint.
   */
  public static UserGazetteer load(InputStream in, String source) throws IOException {
    ParamChecks.requireNonNullArg(in, "in");
    ParamChecks.requireNonBlank(source, "source");
    final GazetteerIndex index = GazetteerIndex.load(in, true, new Rows(source),
        GazetteerIndex.UnmatchableAlternates.REJECT);
    return new UserGazetteer(source, index);
  }

  /**
   * Loads {@link Suppression} rules from a file: one rule per line with up to three
   * tab-separated columns, name, country code, and feature class, where trailing columns may be
   * omitted and an empty column means the filter is absent. Comment and blank lines are skipped
   * like in the entry format, and the file is read as UTF-8, ignoring a leading byte order mark.
   * An empty file holds no rules.
   *
   * @param table The tab-separated rules. Must not be {@code null}.
   * @return The rules in file order. Never {@code null}; possibly empty.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if a line is not a valid rule.
   * @throws IllegalArgumentException Thrown if {@code table} is {@code null}.
   */
  public static List<Suppression> loadSuppressions(Path table) throws IOException {
    ParamChecks.requireNonNullArg(table, "table");
    try (InputStream in = Files.newInputStream(table)) {
      return loadSuppressions(in);
    }
  }

  /**
   * Loads {@link Suppression} rules from a stream in the format documented at
   * {@link #loadSuppressions(Path)}.
   *
   * @param in The tab-separated rules. Must not be {@code null}. The stream is read fully but
   *           not closed.
   * @return The rules in file order. Never {@code null}; possibly empty.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if a line is not a valid rule.
   * @throws IllegalArgumentException Thrown if {@code in} is {@code null}.
   */
  public static List<Suppression> loadSuppressions(InputStream in) throws IOException {
    ParamChecks.requireNonNullArg(in, "in");
    final List<Suppression> rules = new ArrayList<>();
    GazetteerIndex.readDataLines(in, true, (line, lineNumber) -> {
      final TableRow row = new TableRow(line, FIELD_SEPARATOR);
      if (row.columns() > SUPPRESSION_COLUMNS) {
        throw new InvalidFormatException("line " + lineNumber + " has " + row.columns()
            + " columns, expected at most " + SUPPRESSION_COLUMNS);
      }
      try {
        rules.add(new Suppression(row.text(0), row.optional(1), row.optional(2)));
      } catch (IllegalArgumentException e) {
        throw new InvalidFormatException(
            "line " + lineNumber + " is not a suppression rule: " + e.getMessage(), e);
      }
    });
    return List.copyOf(rules);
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
    return Set.of(source);
  }

  /** Parses the rows of one user table into entries scoped to the table's source. */
  private static final class Rows implements GazetteerIndex.RowParser {

    private final String source;

    /**
     * Creates the parser of one table.
     *
     * @param source The dataset identifier of the table's records.
     */
    private Rows(String source) {
      this.source = source;
    }

    /** {@inheritDoc} */
    @Override
    public GazetteerEntry parse(String line, int lineNumber) throws InvalidFormatException {
      final TableRow row = new TableRow(line, FIELD_SEPARATOR);
      if (row.columns() < 2) {
        throw new InvalidFormatException("line " + lineNumber + " has " + row.columns()
            + " columns, expected at least record id and name");
      }
      try {
        final GeoBoundingBox box = box(row.optional(8));
        return new GazetteerEntry(source, row.text(0), row.text(1), row.list(2, LIST_SEPARATOR),
            location(row, box), box, row.optional(5), row.list(9, LIST_SEPARATOR),
            row.population(7), row.optional(6), attributes(row));
      } catch (IllegalArgumentException e) {
        throw new InvalidFormatException(
            "line " + lineNumber + " is not a gazetteer row: " + e.getMessage(), e);
      }
    }

    /**
     * Resolves a row's point location: both coordinate columns when present, otherwise the
     * center of the bounding box.
     *
     * @throws IllegalArgumentException Thrown if only one coordinate is present, or both are
     *     absent and there is no bounding box.
     */
    private GeoPoint location(TableRow row, GeoBoundingBox box) {
      final boolean hasLatitude = row.optional(3) != null;
      if (hasLatitude != (row.optional(4) != null)) {
        throw new IllegalArgumentException(
            "latitude and longitude must be present together or absent together");
      }
      if (hasLatitude) {
        return row.point(3, 4);
      }
      if (box == null) {
        throw new IllegalArgumentException("a row needs coordinates or a bounding box");
      }
      return box.center();
    }

    /**
     * Parses the bounding-box field: four decimal edges in the order west, south, east, north.
     *
     * @param field The trimmed field, or {@code null} when it is absent.
     * @return The box, or {@code null} when the field is absent.
     * @throws IllegalArgumentException Thrown if the field does not hold four valid edges.
     */
    private GeoBoundingBox box(String field) {
      if (field == null) {
        return null;
      }
      final TableRow edges = new TableRow(field, BOX_SEPARATOR);
      if (edges.columns() != BOX_EDGES) {
        throw new IllegalArgumentException(
            "a bounding box must read west,south,east,north, got: " + field);
      }
      return new GeoBoundingBox(edges.decimal(0), edges.decimal(1), edges.decimal(2),
          edges.decimal(3));
    }

    /**
     * Parses the attribute columns, one {@code key=value} pair each, skipping empty columns.
     *
     * @throws IllegalArgumentException Thrown if a column is not a {@code key=value} pair or a
     *     key repeats.
     */
    private Map<String, AttributeValue> attributes(TableRow row) {
      final Map<String, AttributeValue> attributes = new LinkedHashMap<>();
      for (int column = FIRST_ATTRIBUTE_COLUMN; column < row.columns(); column++) {
        final String field = row.text(column);
        if (field.isEmpty()) {
          continue;
        }
        final int separator = field.indexOf(ATTRIBUTE_SEPARATOR);
        if (separator < 1) {
          throw new IllegalArgumentException(
              "an attribute column must read key=value, got: " + field);
        }
        final String key = StringUtil.trimUnicodeWhitespace(field.substring(0, separator));
        if (attributes.put(key, new AttributeValue(
            StringUtil.trimUnicodeWhitespace(field.substring(separator + 1)), source, "")) != null) {
          throw new IllegalArgumentException("the attribute key repeats: " + key);
        }
      }
      return attributes;
    }
  }
}
