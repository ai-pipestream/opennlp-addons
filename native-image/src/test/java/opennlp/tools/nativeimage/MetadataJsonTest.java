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

package opennlp.tools.nativeimage;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests the JSON reader the metadata tests rely on.
 */
public class MetadataJsonTest {

  @Test
  void testReadsNestedValuesInOrder() {
    final Object value = MetadataJson.parse(
        " {\"b\": [true, false, null, -1.5e2], \"a\": {\"glob\": \"x/*.txt\"}, \"c\": []} ");
    assertEquals(Map.of("b", Arrays.asList(true, false, null, -150.0),
        "a", Map.of("glob", "x/*.txt"), "c", List.of()), value);
    assertEquals(List.of("b", "a", "c"), List.copyOf(((Map<?, ?>) value).keySet()));
  }

  @Test
  void testDecodesEscapes() {
    assertEquals("a\"b\\c/d\n\u00e9\ud83d\ude00",
        MetadataJson.parse("\"a\\\"b\\\\c\\/d\\n\\u00e9\\ud83d\\ude00\""));
  }

  @ParameterizedTest(name = "{0}")
  @CsvSource(delimiter = '|', quoteCharacter = '`', value = {
      "{\"a\": 1, \"a\": 2}|member 'a' repeats at offset 13",
      "[1, 2|']' expected at offset 5",
      "{\"a\" 1}|':' expected at offset 5",
      "\"open|unterminated string at offset 5",
      "[nul]|unknown literal at offset 1",
      "\"\\x\"|unknown escape \\x at offset 3",
      "{} {}|trailing content at offset 3",
      "|value expected at offset 0"})
  void testRejectsMalformedInput(String json, String message) {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> MetadataJson.parse(json == null ? "" : json));
    assertEquals(message, e.getMessage());
  }
}
