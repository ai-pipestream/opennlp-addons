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

import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Direct tests for {@link SafetensorsHeaderParser}, complementing the indirect coverage in
 * {@link SafetensorsFileTest}: the file-level tests exercise headers as whole files, these pin
 * the parser's own contract, its error offsets, and every malformed-input branch.
 */
class SafetensorsHeaderParserTest {

  @Test
  void testParsesTensorsInHeaderOrder() throws InvalidFormatException {
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse(
        "{\"beta\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},"
            + "\"alpha\":{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[24,32]}}");

    assertEquals(2, result.tensors().size());
    final TensorInfo beta = result.tensors().get(0);
    assertEquals("beta", beta.name());
    assertEquals("F32", beta.dtype());
    assertArrayEquals(new int[] {2, 3}, beta.shape());
    assertEquals(0, beta.dataOffsetBegin());
    assertEquals(24, beta.dataOffsetEnd());
    final TensorInfo alpha = result.tensors().get(1);
    assertEquals("alpha", alpha.name());
    assertArrayEquals(new int[0], alpha.shape());
    assertEquals(1, alpha.elementCount());
    assertTrue(result.metadata().isEmpty());
  }

  @Test
  void testParsesAnEmptyHeader() throws InvalidFormatException {
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse("{}");

    assertTrue(result.tensors().isEmpty());
    assertTrue(result.metadata().isEmpty());
  }

  @Test
  void testParsesAMetadataOnlyHeader() throws InvalidFormatException {
    final SafetensorsHeaderParser.Result result =
        SafetensorsHeaderParser.parse("{\"__metadata__\":{\"format\":\"pt\"}}");

    assertTrue(result.tensors().isEmpty());
    assertEquals("pt", result.metadata().get("format"));
  }

  @Test
  void testReadsANullMetadataSectionAsNone() throws InvalidFormatException {
    // The reference reader declares the section optional, so it reads null as no section.
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse(
        "{\"__metadata__\":null,\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}");

    assertTrue(result.metadata().isEmpty());
    assertEquals(List.of("w"), result.tensors().stream().map(TensorInfo::name).toList());
  }

  @Test
  void testDecodesEveryEscapeSequence() throws InvalidFormatException {
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse(
        "{\"__metadata__\":{\"note\":\"\\\"\\\\\\/\\b\\f\\n\\r\\t\\u0041\"}}");

    assertEquals("\"\\/\b\f\n\r\tA", result.metadata().get("note"));
  }

  @Test
  void testDecodesEscapedAndSupplementaryTensorNames() throws InvalidFormatException {
    final String record = ":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}";
    // The escapes are split so the Java lexer does not read them as its own.
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse(
        "{\"caf\\" + "u00e9 \\" + "ud83d\\" + "ude00\"" + record + ",\"𝜋\"" + record
            + ",\"\"" + record + "}");

    assertEquals(List.of("café 😀", "𝜋", ""),
        result.tensors().stream().map(TensorInfo::name).toList());
  }

  @Test
  void testSkipsUnknownFieldsOfEveryValueType() throws InvalidFormatException {
    // Fields safetensors may add over time must not break the reader: nested objects, arrays,
    // floating-point numbers, booleans, null, and strings are all skipped structurally.
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse(
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4],"
            + "\"future\":{\"nested\":[1,-2.5e3,true,false,null,\"s\",{\"deep\":[]}]}}}");

    assertEquals(List.of("w"), result.tensors().stream().map(TensorInfo::name).toList());
  }

  @Test
  void testToleratesTrailingWhitespacePadding() throws InvalidFormatException {
    // Writers space-pad the header so the data section starts aligned; padding is part of the
    // declared header length and must parse cleanly.
    final SafetensorsHeaderParser.Result result = SafetensorsHeaderParser.parse(
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}      ");

    assertEquals(1, result.tensors().size());
  }

  @Test
  void testRejectsTrailingGarbage() {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SafetensorsHeaderParser.parse("{} x"));
    assertEquals("Malformed safetensors header at offset 3: Trailing content after the header "
        + "object",
        e.getMessage());
  }

  @Test
  void testRejectsNull() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> SafetensorsHeaderParser.parse(null));

    assertEquals("headerJson must not be null", e.getMessage());
  }

  /**
   * {@return each malformed header with the message it is rejected with; JUnit requires the
   * source to be static}
   */
  static Stream<Arguments> malformedHeaders() {
    final String prefix = "Malformed safetensors header at offset ";
    final String tensor = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]";
    return Stream.of(
        Arguments.of("", prefix + "0: Unexpected end of input"),
        Arguments.of("42", prefix + "1: Expected '{', got '4'"),
        Arguments.of("[]", prefix + "1: Expected '{', got '['"),
        Arguments.of("﻿{}", prefix + "1: Expected '{', got '﻿'"),
        Arguments.of("{\f}", prefix + "2: Expected '\"', got '\f'"),
        Arguments.of("{\"w\" 1}", prefix + "6: Expected ':', got '1'"),
        Arguments.of("{\"w", prefix + "3: Unterminated string"),
        Arguments.of("{\"a\\x\":{}}", prefix + "5: Unknown escape sequence: \\x"),
        // The escapes are split so the Java lexer does not read them as its own.
        Arguments.of("{\"a\\" + "u00", prefix + "5: Truncated \\" + "u escape sequence"),
        Arguments.of("{\"a\\" + "uZZZZ\":{}}",
            prefix + "9: Malformed \\" + "u escape sequence: ZZZZ"),
        // JSON hexadecimal digits are ASCII, and a sign is not a digit.
        Arguments.of("{\"__metadata__\":{\"note\":\"\\" + "uＦＦＦＦ\"}}",
            prefix + "31: Malformed \\" + "u escape sequence: ＦＦＦＦ"),
        Arguments.of("{\"__metadata__\":{\"note\":\"a\\" + "u-0FFb\"}}",
            prefix + "32: Malformed \\" + "u escape sequence: -0FF"),
        Arguments.of("{\"__metadata__\":{\"note\":\"line\nbreak\"}}",
            prefix + "30: Unescaped control character in a string"),
        Arguments.of("{\"w\":5}", prefix + "6: Expected '{', got '5'"),
        Arguments.of("{\"w\":null}", prefix + "6: Expected '{', got 'n'"),
        Arguments.of("{\"w\":{\"dtype\":5,\"shape\":[1],\"data_offsets\":[0,4]}}",
            prefix + "15: Expected '\"', got '5'"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":null,\"data_offsets\":[0,4]}}",
            prefix + "29: Expected '[', got 'n'"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"dtype\":\"F16\",\"shape\":[1],"
            + "\"data_offsets\":[0,4]}}",
            prefix + "28: Tensor 'w' field 'dtype' appears more than once"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"shape\":[2],"
            + "\"data_offsets\":[0,4]}}",
            prefix + "40: Tensor 'w' field 'shape' appears more than once"),
        Arguments.of(tensor + ",\"data_offsets\":[4,8]}}",
            prefix + "68: Tensor 'w' field 'data_offsets' appears more than once"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}",
            prefix + "50: Tensor 'w' data_offsets must have exactly 2 elements, got 1"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4,8]}}",
            prefix + "54: Tensor 'w' data_offsets must have exactly 2 elements, got 3"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,0]}}",
            prefix + "52: Tensor 'w' data_offsets end before they begin, got [4, 0]"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4.0]}}",
            prefix + "52: Expected ',' or ']' in a number array, got '.'"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[\"x\"],\"data_offsets\":[0,4]}}",
            prefix + "29: Malformed number"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[01],\"data_offsets\":[0,4]}}",
            prefix + "30: Malformed number: leading zeros are not allowed"),
        Arguments.of("{\"w\":{\"dtype\":\"F32\",\"shape\":[99999999999999999999],"
            + "\"data_offsets\":[0,4]}}",
            prefix + "49: Integer out of the long range: 99999999999999999999"),
        // Skipped unknown fields still hold their values to the JSON grammar.
        Arguments.of(tensor + ",\"unknown\":1e++--..5}}",
            prefix + "66: Malformed number: digit expected in the exponent"),
        Arguments.of(tensor + ",\"unknown\":1.}}",
            prefix + "65: Malformed number: digit expected after the decimal point"),
        Arguments.of(tensor + ",\"unknown\":-}}", prefix + "64: Malformed number"),
        Arguments.of(tensor + ",\"unknown\":nul}}",
            prefix + "63: Unexpected character while skipping a value: 'n'"),
        Arguments.of("{\"__metadata__\":{},\"__metadata__\":{}}",
            prefix + "34: Field '__metadata__' appears more than once"),
        Arguments.of("{\"__metadata__\":null,\"__metadata__\":{}}",
            prefix + "36: Field '__metadata__' appears more than once"),
        Arguments.of("{\"__metadata__\":{\"format\":\"pt\",\"format\":\"tf\"}}",
            prefix + "44: Metadata field 'format' appears more than once"),
        Arguments.of("{\"__metadata__\":{\"version\":1}}", prefix + "28: Expected '\"', got '1'"),
        Arguments.of("{\"__metadata__\":[]}", prefix + "17: Expected '{', got '['"),
        Arguments.of(tensor + "}", prefix + "53: Unexpected end of input"),
        Arguments.of(tensor + "},}", prefix + "54: Trailing comma after a header entry"));
  }

  @ParameterizedTest
  @MethodSource("malformedHeaders")
  void testRejectsMalformedHeaders(String header, String message) {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SafetensorsHeaderParser.parse(header));

    assertEquals(message, e.getMessage());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', quoteCharacter = '`', value = {
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-1,4]}}|Malformed safetensors"
          + " header at offset 53: Tensor 'w' data_offsets must not be negative, got [-1, 4]",
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,-4]}}|Malformed safetensors"
          + " header at offset 53: Tensor 'w' data_offsets must not be negative, got [0, -4]",
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}|Malformed safetensors"
          + " header at offset 32: Tensor 'w' shape dimension -1 is outside 0 to 2147483647",
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,4294967296],\"data_offsets\":[0,4]}}|Malformed"
          + " safetensors header at offset 42: Tensor 'w' shape dimension 4294967296 is outside"
          + " 0 to 2147483647"
  })
  void testNamesTheTensorAndValueOfANegativeOffsetOrDimension(String header, String message) {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SafetensorsHeaderParser.parse(header));

    assertEquals(message, e.getMessage());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', quoteCharacter = '`', value = {
      "{\"w\":{}}|7|dtype, shape, data_offsets",
      "{\"w\":{\"future\":1}}|17|dtype, shape, data_offsets",
      "{\"w\":{\"shape\":[1],\"data_offsets\":[0,4]}}|39|dtype",
      "{\"w\":{\"dtype\":\"F32\",\"data_offsets\":[0,4]}}|41|shape",
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[1]}}|32|data_offsets",
      "{\"w\":{\"shape\":[1]}}|18|dtype, data_offsets"
  })
  void testNamesTheMissingFieldsOfATensor(String header, int offset, String missing) {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> SafetensorsHeaderParser.parse(header));

    assertEquals("Malformed safetensors header at offset " + offset + ": Tensor 'w' is missing "
        + missing, e.getMessage());
  }

  @Test
  void testWellFormedNumbersInSkippedFieldsAreAccepted() throws InvalidFormatException {
    final String header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],"
        + "\"data_offsets\":[0,4],\"a\":-1.5e+10,\"b\":0.25,\"c\":3}}";
    assertEquals(1, SafetensorsHeaderParser.parse(header).tensors().size());
  }
}
