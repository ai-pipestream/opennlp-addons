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

import java.nio.file.Path;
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

  /** What error messages call the header text. */
  private static final String HEADER_NAME = "safetensors header";

  private static final String METADATA_KEY = "__metadata__";

  /** The field of a tensor record that names its element type. */
  private static final String DTYPE_FIELD = "dtype";

  /** The field of a tensor record that lists its dimensions. */
  private static final String SHAPE_FIELD = "shape";

  /** The field of a tensor record that holds its byte range in the data section. */
  private static final String DATA_OFFSETS_FIELD = "data_offsets";

  /** The JSON literal the reference reader accepts as an absent {@code __metadata__} section. */
  private static final String NULL_LITERAL = "null";

  private final JsonCursor cursor;

  /**
   * Wraps the header text in a cursor; driven by {@link #parse(String, String)}.
   *
   * @param text      The header's JSON text.
   * @param inputName What the text is, for error messages.
   */
  private SafetensorsHeaderParser(String text, String inputName) {
    this.cursor = new JsonCursor(text, inputName);
  }

  /**
   * Parses a safetensors header, naming it "safetensors header" in error messages.
   *
   * @param headerJson The header's JSON text, decoded from the file's header bytes. Must not be
   *                   {@code null}.
   * @return The parse result: the declared tensors, in header order, and the
   *     {@code __metadata__} string map (empty when the header has none).
   * @throws IllegalArgumentException Thrown if {@code headerJson} is {@code null}.
   * @throws InvalidFormatException Thrown if {@code headerJson} is malformed.
   */
  static Result parse(String headerJson) throws InvalidFormatException {
    return parse(headerJson, HEADER_NAME);
  }

  /**
   * Parses the safetensors header of a file.
   *
   * @param headerJson The header's JSON text, decoded from the file's header bytes. Must not be
   *                   {@code null}.
   * @param file       The file the header was read from, named in error messages. Must not be
   *                   {@code null}.
   * @return The parse result: the declared tensors, in header order, and the
   *     {@code __metadata__} string map (empty when the header has none).
   * @throws IllegalArgumentException Thrown if an argument is {@code null}.
   * @throws InvalidFormatException Thrown if {@code headerJson} is malformed.
   */
  static Result parse(String headerJson, Path file) throws InvalidFormatException {
    ParamChecks.requireNonNullArg(file, "file");
    return parse(headerJson, HEADER_NAME + " of " + file);
  }

  /**
   * Parses a safetensors header under the given name.
   *
   * @param headerJson The header's JSON text. Must not be {@code null}.
   * @param inputName  What the text is, for error messages.
   * @return The parse result.
   * @throws IllegalArgumentException Thrown if {@code headerJson} is {@code null}.
   * @throws InvalidFormatException Thrown if {@code headerJson} is malformed.
   */
  private static Result parse(String headerJson, String inputName)
      throws InvalidFormatException {
    ParamChecks.requireNonNullArg(headerJson, "headerJson");
    return new SafetensorsHeaderParser(headerJson, inputName).parseTop();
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
   * @throws InvalidFormatException Thrown if the record is malformed, repeats or lacks one of
   *     its fields, or holds an invalid shape or byte range.
   */
  private TensorInfo parseTensorInfo(String name) throws InvalidFormatException {
    String dtype = null;
    int[] shape = null;
    long[] offsets = null;
    for (String field = cursor.firstKey(); field != null;
         field = cursor.nextKey("in tensor '" + name + "'")) {
      switch (field) {
        case DTYPE_FIELD -> {
          requireFirst(dtype, name, field);
          dtype = cursor.parseString();
        }
        case SHAPE_FIELD -> {
          requireFirst(shape, name, field);
          shape = parseShape(name);
        }
        case DATA_OFFSETS_FIELD -> {
          requireFirst(offsets, name, field);
          offsets = parseDataOffsets(name);
        }
        default -> cursor.skipValue();
      }
    }
    final List<String> missing = new ArrayList<>();
    if (dtype == null) {
      missing.add(DTYPE_FIELD);
    }
    if (shape == null) {
      missing.add(SHAPE_FIELD);
    }
    if (offsets == null) {
      missing.add(DATA_OFFSETS_FIELD);
    }
    if (!missing.isEmpty()) {
      throw cursor.malformed("Tensor '" + name + "' is missing " + String.join(", ", missing));
    }
    return new TensorInfo(name, dtype, shape, offsets[0], offsets[1]);
  }

  /**
   * Rejects a field that a tensor record repeats.
   *
   * @param value The value already read for the field, or {@code null} when there is none.
   * @param name  The tensor's name, for the error message.
   * @param field The field's name.
   * @throws InvalidFormatException Thrown if {@code value} is not {@code null}.
   */
  private void requireFirst(Object value, String name, String field)
      throws InvalidFormatException {
    if (value != null) {
      throw cursor.malformed("Tensor '" + name + "' field '" + field + "' appears more than once");
    }
  }

  /**
   * {@return a tensor's {@code data_offsets}: a JSON array of a non-negative begin and an end
   * that is not before it}
   *
   * @param name The tensor's name, for the error message.
   * @throws InvalidFormatException Thrown if the array is malformed, does not hold exactly two
   *     integers, or holds a negative or reversed pair.
   */
  private long[] parseDataOffsets(String name) throws InvalidFormatException {
    final long[] offsets = parseLongArray();
    if (offsets.length != 2) {
      throw cursor.malformed("Tensor '" + name + "' data_offsets must have exactly 2 "
          + "elements, got " + offsets.length);
    }
    if (offsets[0] < 0 || offsets[1] < 0) {
      throw cursor.malformed("Tensor '" + name + "' data_offsets must not be negative, got ["
          + offsets[0] + ", " + offsets[1] + "]");
    }
    if (offsets[1] < offsets[0]) {
      throw cursor.malformed("Tensor '" + name + "' data_offsets end before they begin, got ["
          + offsets[0] + ", " + offsets[1] + "]");
    }
    return offsets;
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
