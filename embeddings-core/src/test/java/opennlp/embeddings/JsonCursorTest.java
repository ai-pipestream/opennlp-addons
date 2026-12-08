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
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

class JsonCursorTest {

  private static final String INPUT = "test input";
  private static final String TRAILING_CONTENT = "Trailing content";

  @Test
  void testRejectsExcessiveNesting() {
    final String json = "[".repeat(129) + "null" + "]".repeat(129);
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class, cursor::skipValue);

    assertEquals("Malformed test input at offset 128: JSON nesting depth exceeds 128",
        e.getMessage());
  }

  @Test
  void testWalksTheKeysOfAnObject() throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor("{ \"a\" : 1 , \"b\\u0063\":[2] }", INPUT);
    final List<String> keys = new ArrayList<>();
    final List<String> rawKeys = new ArrayList<>();

    for (String key = cursor.firstKey(); key != null; key = cursor.nextKey("after a field")) {
      keys.add(key);
      rawKeys.add(cursor.rawKey());
      cursor.skipValue();
    }

    assertEquals(List.of("a", "bc"), keys);
    assertEquals(List.of("\"a\"", "\"b\\u0063\""), rawKeys);
    cursor.requireEnd(TRAILING_CONTENT);
  }

  @Test
  void testWalksTheElementsOfAnArray() throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor("[ 1 , 2,3 ]", INPUT);
    final List<Long> values = new ArrayList<>();

    for (boolean more = cursor.firstElement(); more; more = cursor.nextElement("in an array")) {
      values.add(cursor.parseLong());
    }

    assertEquals(List.of(1L, 2L, 3L), values);
    cursor.requireEnd(TRAILING_CONTENT);
  }

  @ParameterizedTest
  @CsvSource({"0, 0", "-0, 0", "42, 42", "-9223372036854775808, -9223372036854775808",
      "9223372036854775807, 9223372036854775807"})
  void testParsesAnInteger(String json, long expected) throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    assertEquals(expected, cursor.parseLong());
    cursor.requireEnd(TRAILING_CONTENT);
  }

  @ParameterizedTest
  @CsvSource({"0, 0", "-0.5, -0.5", "1.5e3, 1500", "2E-2, 0.02", "1e+2, 100",
      "1e308, 1e308"})
  void testParsesANumber(String json, double expected) throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    assertEquals(expected, cursor.parseDouble());
    cursor.requireEnd(TRAILING_CONTENT);
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', quoteCharacter = '`', value = {
      "1e400|Malformed test input at offset 5: Number is not finite: 1e400",
      "-1e400|Malformed test input at offset 6: Number is not finite: -1e400",
      ".5|Malformed test input at offset 0: Malformed number",
      "01.5|Malformed test input at offset 1: Malformed number: leading zeros are not allowed",
      "1.|Malformed test input at offset 2: Malformed number: digit expected after the decimal"
          + " point",
      "1e|Malformed test input at offset 2: Malformed number: digit expected in the exponent",
      "``|Malformed test input at offset 0: Unexpected end of input"})
  void testRejectsAMalformedOrInfiniteNumber(String json, String message) {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, cursor::parseDouble);

    assertEquals(message, e.getMessage());
  }

  @ParameterizedTest
  @CsvSource({"true, true", "false, false"})
  void testParsesABoolean(String json, boolean expected) throws InvalidFormatException {
    assertEquals(expected, new JsonCursor(json, INPUT).parseBoolean());
  }

  @ParameterizedTest
  @ValueSource(strings = {"null", "TRUE", "1", "\"true\""})
  void testRejectsAValueThatIsNotABoolean(String json) {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        new JsonCursor(json, INPUT)::parseBoolean);

    assertEquals("Malformed test input at offset 0: Expected a boolean", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"99999999999999999999", "-9223372036854775809"})
  void testReportsAnIntegerOutsideTheLongRangeWithItsCause(String json) {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class, cursor::parseLong);

    assertEquals("Malformed test input at offset " + json.length()
        + ": Integer out of the long range: " + json, e.getMessage());
    assertInstanceOf(NumberFormatException.class, e.getCause());
  }

  @ParameterizedTest
  @ValueSource(strings = {"{}", "{ }", "{\n\t}"})
  void testAnEmptyObjectHasNoKeys(String json) throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    assertNull(cursor.firstKey());
    cursor.requireEnd(TRAILING_CONTENT);
  }

  @ParameterizedTest
  @ValueSource(strings = {"[]", "[ ]", "[\r\n]"})
  void testAnEmptyArrayHasNoElements(String json) throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    assertFalse(cursor.firstElement());
    cursor.requireEnd(TRAILING_CONTENT);
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', quoteCharacter = '`', value = {
      "{\"a\":1,}|Malformed test input at offset 7: Trailing comma while skipping an object",
      "{\"a\":1;\"b\":2}|Malformed test input at offset 7: Expected ',' or '}' while skipping an"
          + " object, got ';'",
      "[1,]|Malformed test input at offset 3: Trailing comma while skipping an array",
      "[1 2]|Malformed test input at offset 4: Expected ',' or ']' while skipping an array,"
          + " got '2'",
      "[1\u0663]|Malformed test input at offset 3: Expected ',' or ']' while skipping an array,"
          + " got '\u0663'",
      "\u0663|Malformed test input at offset 0: Unexpected character while skipping a value:"
          + " '\u0663'"})
  void testRejectsMalformedInput(String json, String message) {
    final JsonCursor cursor = new JsonCursor(json, INPUT);

    final InvalidFormatException e = assertThrows(InvalidFormatException.class, cursor::skipValue);

    assertEquals(message, e.getMessage());
  }
}
