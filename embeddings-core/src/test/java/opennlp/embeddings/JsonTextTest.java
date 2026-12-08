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

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** The JSON value reader shared across the module's packages. */
class JsonTextTest {

  @ParameterizedTest
  @ValueSource(strings = {"01", "1.", ".1", "1e309", "-", "9223372036854775808"})
  void testRejectsInvalidNumbers(String text) {
    assertThrows(InvalidFormatException.class, () -> JsonText.parse(text, "test input"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"\"line\nbreak\"", "\"tab\tcharacter\""})
  void testRejectsUnescapedControlCharacters(String text) {
    assertThrows(InvalidFormatException.class, () -> JsonText.parse(text, "test input"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"\"\\u+041\"", "\"\\u-041\"", "\"\\u\uFF10\uFF10\uFF14\uFF11\"",
      "\"\\u 041\"", "\"\\u004\""})
  void testRejectsUnicodeEscapesWithoutFourAsciiHexDigits(String text) {
    assertThrows(InvalidFormatException.class, () -> JsonText.parse(text, "test input"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"[1,]", "{\"a\":1,}", "[1 2]", "{\"a\" 1}", "nul", "[", "{}x"})
  void testRejectsMalformedStructure(String text) {
    assertThrows(InvalidFormatException.class, () -> JsonText.parse(text, "test input"));
  }

  @Test
  void testAcceptsUnicodeEscapes() throws InvalidFormatException {
    assertEquals("A\u00e9\uD83D\uDE00",
        JsonText.parse("\"\\u0041\\u00E9\\ud83d\\uDE00\"", "test input"));
  }

  /**
   * The JSON grammar allows any four-digit escape, so an unpaired surrogate escape is accepted
   * and kept as that UTF-16 unit, as {@link JsonText#quote(CharSequence)} writes it.
   */
  @Test
  void testAcceptsUnpairedSurrogateEscapes() throws InvalidFormatException {
    assertEquals("\uD83D", JsonText.parse("\"\\uD83D\"", "test input"));
    assertEquals("\uDE00x", JsonText.parse("\"\\uDE00x\"", "test input"));
    assertEquals("\uDE00\uD83D", JsonText.parse("\"\\uDE00\\uD83D\"", "test input"));
  }

  @Test
  void testRejectsDuplicateObjectMembers() {
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> JsonText.parse("{\"id\": \"first\", \"id\": \"second\"}", "test input"));
    assertEquals("Malformed test input at offset 22: Duplicate object member 'id'",
        e.getMessage());
  }

  @Test
  void testRejectsWhitespaceOutsideJsonGrammar() {
    assertThrows(InvalidFormatException.class, () -> JsonText.parse("\u2003null", "test input"));
  }

  @Test
  void testRejectsNestingBeyondTheLimit() {
    final String deep = "[".repeat(129) + "]".repeat(129);
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> JsonText.parse(deep, "test input"));
    assertEquals("Malformed test input at offset 128: JSON nesting depth exceeds 128",
        e.getMessage());
  }

  @Test
  void testAcceptsJsonNumbers() throws InvalidFormatException {
    assertEquals(0L, JsonText.parse("0", "test input"));
    assertEquals(0L, JsonText.parse("-0", "test input"));
    assertEquals(12L, JsonText.parse("12", "test input"));
    assertEquals(-1.25, JsonText.parse("-1.25", "test input"));
    assertEquals(1000.0, JsonText.parse("1e3", "test input"));
  }

  @Test
  void testParsesNestedValuesInInputOrder() throws InvalidFormatException {
    final Map<String, Object> expected = new LinkedHashMap<>();
    expected.put("z", List.of(1L, "two", true));
    expected.put("a", null);
    expected.put("m", Map.of("x", 2.5));
    final Object parsed = JsonText.parse(
        " {\"z\": [1, \"two\", true], \"a\": null, \"m\": {\"x\": 2.5}} ", "test input");
    assertEquals(expected, parsed);
    assertEquals(List.of("z", "a", "m"),
        Arrays.asList(((Map<?, ?>) parsed).keySet().toArray()));
  }

  @Test
  void testParsesTheNullLiteral() throws InvalidFormatException {
    assertNull(JsonText.parse("null", "test input"));
  }

  @Test
  void testQuotedTextParsesBackUnchanged() throws InvalidFormatException {
    final String text = "quote \" slash \\ \b\f\n\r\t \u0001 caf\u00e9 \uD83D\uDE00 \uD800 end";
    assertEquals(text, JsonText.parse(JsonText.quote(text), "test input"));
  }

  @Test
  void testRejectsNullArguments() {
    assertEquals("text must not be null", assertThrows(IllegalArgumentException.class,
        () -> JsonText.parse(null, "test input")).getMessage());
    assertEquals("inputName must not be null", assertThrows(IllegalArgumentException.class,
        () -> JsonText.parse("null", null)).getMessage());
    assertEquals("value must not be null", assertThrows(IllegalArgumentException.class,
        () -> JsonText.quote(null)).getMessage());
  }
}
