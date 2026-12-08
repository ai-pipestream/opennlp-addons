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

import java.util.stream.Stream;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The JSON string escapes. The characters that need escaping are illegal in file names on
 * Windows, so a teacher directory cannot carry them there and the escaper is tested directly.
 */
class JsonStringsTest {

  /** {@return each text with its JSON literal; JUnit requires the source to be static} */
  static Stream<Arguments> escapes() {
    return Stream.of(
        Arguments.of("plain", "\"plain\""),
        Arguments.of("teacher\"quoted", "\"teacher\\\"quoted\""),
        Arguments.of("back\\slash", "\"back\\\\slash\""),
        Arguments.of("line\nbreak", "\"line\\nbreak\""),
        Arguments.of("tab\there", "\"tab\\there\""),
        Arguments.of("\b\f\r", "\"\\b\\f\\r\""),
        Arguments.of("\u0001\u001f", "\"\\u0001\\u001f\""),
        Arguments.of("caf\u00e9 \uD83D\uDE00", "\"caf\u00e9 \uD83D\uDE00\""),
        // UTF-8 cannot encode an unpaired surrogate, so it is escaped to survive the file.
        Arguments.of("\uD800", "\"\\ud800\""),
        Arguments.of("a\uDC00b", "\"a\\udc00b\""),
        Arguments.of("\uDE00\uD83D", "\"\\ude00\\ud83d\""));
  }

  @ParameterizedTest
  @MethodSource("escapes")
  void testQuotesAndEscapes(String value, String json) {
    assertEquals(json, JsonStrings.quote(value));
  }

  @ParameterizedTest
  @MethodSource("escapes")
  void testTheCursorReadsTheQuotedTextBack(String value, String json)
      throws InvalidFormatException {
    final JsonCursor cursor = new JsonCursor(JsonStrings.quote(value), "quoted text");

    assertEquals(value, cursor.parseString());
    cursor.requireEnd("Trailing content");
  }
}
