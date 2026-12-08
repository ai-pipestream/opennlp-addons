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
import java.util.List;

import opennlp.tools.geo.GeoPoint;
import opennlp.tools.util.StringUtil;

/**
 * The fields of one row of a separated table, read the way the table loaders of this package
 * read them: a field is trimmed of Unicode whitespace, and a missing or empty field is absent.
 * Numbers are written with ASCII digits, as {@link Double#parseDouble(String)} and
 * {@link Long#parseLong(String)} read them, the notation every table format of this package
 * uses.
 */
final class TableRow {

  private final String[] fields;

  /**
   * Splits one line into its fields, keeping every empty field.
   *
   * @param line      The line. Must not be {@code null}.
   * @param separator The field separator of the table format.
   */
  TableRow(String line, char separator) {
    this.fields = StringUtil.split(line, separator, GazetteerIndex.KEEP_EMPTY_FIELDS);
  }

  /** {@return the number of fields, the separator count plus one} */
  int columns() {
    return fields.length;
  }

  /**
   * {@return the field at {@code column} trimmed of Unicode whitespace; empty when the row has
   * no such column}
   *
   * @param column The zero-based column.
   */
  String text(int column) {
    return column < fields.length ? StringUtil.trimUnicodeWhitespace(fields[column]) : "";
  }

  /**
   * {@return the trimmed field at {@code column}, or {@code null} when it is absent}
   *
   * @param column The zero-based column.
   */
  String optional(int column) {
    final String text = text(column);
    return text.isEmpty() ? null : text;
  }

  /**
   * {@return the decimal number at {@code column}}
   *
   * @param column The zero-based column.
   * @throws NumberFormatException Thrown if the field is not a decimal number.
   */
  double decimal(int column) {
    return Double.parseDouble(text(column));
  }

  /**
   * {@return the point whose latitude and longitude, in decimal degrees, are at the given
   * columns}
   *
   * @param latitudeColumn  The zero-based column of the latitude.
   * @param longitudeColumn The zero-based column of the longitude.
   * @throws IllegalArgumentException Thrown if a coordinate is not a decimal number or out of
   *     range.
   */
  GeoPoint point(int latitudeColumn, int longitudeColumn) {
    return new GeoPoint(decimal(latitudeColumn), decimal(longitudeColumn));
  }

  /**
   * {@return the population at {@code column}, or {@code 0}, the unknown population of a
   * {@link opennlp.tools.geo.GazetteerEntry}, when the field is absent}
   *
   * @param column The zero-based column.
   * @throws NumberFormatException Thrown if the field is not a whole number.
   */
  long population(int column) {
    final String text = text(column);
    return text.isEmpty() ? 0L : Long.parseLong(text);
  }

  /**
   * Splits a list field into its elements, each trimmed of Unicode whitespace; empty elements
   * are dropped.
   *
   * @param column    The zero-based column.
   * @param separator The separator between the elements.
   * @return The non-empty elements in field order; empty when the field is absent.
   */
  List<String> list(int column, char separator) {
    final List<String> elements = new ArrayList<>();
    for (final String element : StringUtil.split(text(column), separator)) {
      final String trimmed = StringUtil.trimUnicodeWhitespace(element);
      if (!trimmed.isEmpty()) {
        elements.add(trimmed);
      }
    }
    return elements;
  }
}
