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
package opennlp.embeddings;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;

/**
 * A cursor parser for the JSON header of a safetensors file: a flat object of tensor name to a
 * {@code dtype}/{@code shape}/{@code data_offsets} record, plus an optional {@code __metadata__}
 * string map, which may also be {@code null}. Input outside that structure is rejected.
 */
final class SafetensorsHeaderParser {

  private static final String METADATA_KEY = "__metadata__";

  /** The JSON literal the reference reader accepts as an absent {@code __metadata__} section. */
  private static final String NULL_LITERAL = "null";

  private final JsonCursor cursor;

  /** Wraps the header text in a cursor; driven by {@link #parse(String)}. */
  private SafetensorsHeaderParser(String text) {
    this.cursor = new JsonCursor(text, "safetensors header");
  }

  /**
   * Parses a safetensors header.
   *
   * @param headerJson The header's JSON text, decoded from the file's header bytes. Must not be
   *                   {@code null}.
   * @return The parse result: the declared tensors, in header order, and the
   *     {@code __metadata__} string map (empty when the header has none).
   * @throws IllegalArgumentException Thrown if {@code headerJson} is {@code null}.
   * @throws InvalidFormatException Thrown if {@code headerJson} is malformed.
   */
  static Result parse(String headerJson) throws InvalidFormatException {
    ParamChecks.requireNonNullArg(headerJson, "headerJson");
    final SafetensorsHeaderParser parser = new SafetensorsHeaderParser(headerJson);
    return parser.parseTop();
  }

  /** {@return the parsed header: its tensors in header order and the {@code __metadata__} map} */
  private Result parseTop() throws InvalidFormatException {
    final List<TensorInfo> tensors = new ArrayList<>();
    Map<String, String> metadata = Map.of();
    boolean metadataSeen = false;
    cursor.skipWhitespace();
    for (String key = cursor.firstKey(); key != null;
         key = cursor.nextKey("after a header entry")) {
      if (METADATA_KEY.equals(key)) {
        if (metadataSeen) {
          throw cursor.malformed("Field '__metadata__' appears more than once");
        }
        metadataSeen = true;
        if (!cursor.consumeLiteral(NULL_LITERAL)) {
          metadata = parseStringMap();
        }
      } else {
        tensors.add(parseTensorInfo(key));
      }
    }
    requireEnd();
    return new Result(tensors, metadata);
  }

  /**
   * Requires the rest of the header to be whitespace only. Trailing whitespace is legal (writers
   * space-pad the header to align the data section); other trailing content is a length mismatch.
   */
  private void requireEnd() throws InvalidFormatException {
    cursor.requireEnd("Trailing content after the header object");
  }

  /**
   * {@return one tensor's metadata, parsed from its header record}
   *
   * @param name The tensor's name, the key it was declared under.
   */
  private TensorInfo parseTensorInfo(String name) throws InvalidFormatException {
    String dtype = null;
    int[] shape = null;
    long dataOffsetBegin = 0;
    long dataOffsetEnd = 0;
    boolean dtypeSeen = false;
    boolean shapeSeen = false;
    boolean dataOffsetsSeen = false;
    String field = cursor.firstKey();
    if (field == null) {
      throw cursor.malformed("Tensor '" + name + "' has an empty object; missing dtype, shape, "
          + "and data_offsets");
    }
    for (; field != null; field = cursor.nextKey("in tensor '" + name + "'")) {
      switch (field) {
        case "dtype" -> {
          if (dtypeSeen) {
            throw cursor.malformed("Tensor '" + name + "' field 'dtype' appears more than once");
          }
          dtypeSeen = true;
          dtype = cursor.parseString();
        }
        case "shape" -> {
          if (shapeSeen) {
            throw cursor.malformed("Tensor '" + name + "' field 'shape' appears more than once");
          }
          shapeSeen = true;
          shape = parseShape(name);
        }
        case "data_offsets" -> {
          if (dataOffsetsSeen) {
            throw cursor.malformed(
                "Tensor '" + name + "' field 'data_offsets' appears more than once");
          }
          dataOffsetsSeen = true;
          final long[] offsets = parseLongArray();
          if (offsets.length != 2) {
            throw cursor.malformed("Tensor '" + name + "' data_offsets must have exactly 2 "
                + "elements, got " + offsets.length);
          }
          if (offsets[0] < 0 || offsets[1] < 0) {
            throw cursor.malformed("Tensor '" + name + "' data_offsets must not be negative, got ["
                + offsets[0] + ", " + offsets[1] + "]");
          }
          dataOffsetBegin = offsets[0];
          dataOffsetEnd = offsets[1];
        }
        default -> cursor.skipValue();
      }
    }
    if (dtype == null || shape == null || !dataOffsetsSeen) {
      throw cursor.malformed("Tensor '" + name + "' is missing dtype, shape, or data_offsets");
    }
    if (dataOffsetEnd < dataOffsetBegin) {
      throw cursor.malformed("Tensor '" + name
          + "' has data_offsets whose end precedes their beginning");
    }
    return new TensorInfo(name, dtype, shape, dataOffsetBegin, dataOffsetEnd);
  }

  /** {@return a JSON object of string values, used for the {@code __metadata__} map} */
  private Map<String, String> parseStringMap() throws InvalidFormatException {
    final Map<String, String> map = new LinkedHashMap<>();
    for (String key = cursor.firstKey(); key != null; key = cursor.nextKey("in __metadata__")) {
      if (map.putIfAbsent(key, cursor.parseString()) != null) {
        throw cursor.malformed("Metadata field '" + key + "' appears more than once");
      }
    }
    return map;
  }

  /**
   * {@return a tensor's shape: a JSON array of dimensions from 0 to {@link Integer#MAX_VALUE}}
   *
   * @param name The tensor's name, for the error message.
   * @throws InvalidFormatException Thrown if the array is malformed or a dimension is outside
   *     that range.
   */
  private int[] parseShape(String name) throws InvalidFormatException {
    final long[] longs = parseLongArray();
    final int[] ints = new int[longs.length];
    for (int i = 0; i < longs.length; i++) {
      if (longs[i] < 0 || longs[i] > Integer.MAX_VALUE) {
        throw cursor.malformed("Tensor '" + name + "' shape dimension " + longs[i]
            + " is outside 0 to " + Integer.MAX_VALUE);
      }
      ints[i] = (int) longs[i];
    }
    return ints;
  }

  /** {@return a JSON array of integers as a {@code long[]}} */
  private long[] parseLongArray() throws InvalidFormatException {
    final List<Long> values = new ArrayList<>();
    for (boolean more = cursor.firstElement(); more;
         more = cursor.nextElement("in a number array")) {
      values.add(cursor.parseLong());
    }
    final long[] array = new long[values.size()];
    for (int i = 0; i < array.length; i++) {
      array[i] = values.get(i);
    }
    return array;
  }

  /**
   * The parsed header: the declared tensors, in header order, and the {@code __metadata__}
   * string map.
   *
   * @param tensors  The declared tensors, in header order. Never {@code null}.
   * @param metadata The {@code __metadata__} string map, empty when the header has none. Never
   *                 {@code null}.
   */
  record Result(List<TensorInfo> tensors, Map<String, String> metadata) {
  }
}
