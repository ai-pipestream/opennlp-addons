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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads a JSON document into maps, lists, strings, numbers, booleans and {@code null}, so that
 * the tests can check the reachability metadata by its structure instead of its layout.
 * Objects keep the order of their members, and a member that repeats is rejected.
 */
final class MetadataJson {

  private static final String LITERAL_TRUE = "true";
  private static final String LITERAL_FALSE = "false";
  private static final String LITERAL_NULL = "null";

  private final String text;
  private int at;

  private MetadataJson(String text) {
    this.text = text;
  }

  /**
   * Parses one JSON document.
   *
   * @param text The document.
   * @return The value of the document: a {@link Map}, {@link List}, {@link String},
   *         {@link Double}, {@link Boolean} or {@code null}.
   * @throws IllegalArgumentException Thrown if {@code text} is not one well formed JSON value.
   */
  static Object parse(String text) {
    final MetadataJson reader = new MetadataJson(text);
    final Object value = reader.value();
    reader.skipWhitespace();
    if (reader.at != text.length()) {
      throw reader.error("trailing content");
    }
    return value;
  }

  private Object value() {
    skipWhitespace();
    if (at >= text.length()) {
      throw error("value expected");
    }
    final char c = text.charAt(at);
    return switch (c) {
      case '{' -> object();
      case '[' -> array();
      case '"' -> string();
      case 't' -> literal(LITERAL_TRUE, Boolean.TRUE);
      case 'f' -> literal(LITERAL_FALSE, Boolean.FALSE);
      case 'n' -> literal(LITERAL_NULL, null);
      default -> number();
    };
  }

  private Map<String, Object> object() {
    final Map<String, Object> members = new LinkedHashMap<>();
    at++;
    skipWhitespace();
    if (peek('}')) {
      at++;
      return members;
    }
    while (true) {
      skipWhitespace();
      if (!peek('"')) {
        throw error("member name expected");
      }
      final String name = string();
      skipWhitespace();
      expect(':');
      if (members.containsKey(name)) {
        throw error("member '" + name + "' repeats");
      }
      members.put(name, value());
      skipWhitespace();
      if (peek(',')) {
        at++;
      } else {
        expect('}');
        return members;
      }
    }
  }

  private List<Object> array() {
    final List<Object> elements = new ArrayList<>();
    at++;
    skipWhitespace();
    if (peek(']')) {
      at++;
      return elements;
    }
    while (true) {
      elements.add(value());
      skipWhitespace();
      if (peek(',')) {
        at++;
      } else {
        expect(']');
        return elements;
      }
    }
  }

  private String string() {
    at++;
    final StringBuilder value = new StringBuilder();
    while (at < text.length()) {
      final char c = text.charAt(at++);
      if (c == '"') {
        return value.toString();
      }
      if (c < ' ') {
        throw error("control character in a string");
      }
      if (c != '\\') {
        value.append(c);
        continue;
      }
      if (at >= text.length()) {
        break;
      }
      final char escaped = text.charAt(at++);
      switch (escaped) {
        case '"', '\\', '/' -> value.append(escaped);
        case 'b' -> value.append('\b');
        case 'f' -> value.append('\f');
        case 'n' -> value.append('\n');
        case 'r' -> value.append('\r');
        case 't' -> value.append('\t');
        case 'u' -> value.append(unicodeEscape());
        default -> throw error("unknown escape \\" + escaped);
      }
    }
    throw error("unterminated string");
  }

  private char unicodeEscape() {
    if (at + 4 > text.length()) {
      throw error("incomplete \\u escape");
    }
    int code = 0;
    for (int i = 0; i < 4; i++) {
      final int digit = Character.digit(text.charAt(at++), 16);
      if (digit < 0) {
        throw error("invalid \\u escape");
      }
      code = code * 16 + digit;
    }
    return (char) code;
  }

  private Object literal(String word, Boolean value) {
    if (!text.startsWith(word, at)) {
      throw error("unknown literal");
    }
    at += word.length();
    return value;
  }

  private Double number() {
    final int start = at;
    while (at < text.length() && isNumberChar(text.charAt(at))) {
      at++;
    }
    if (start == at) {
      throw error("unexpected character '" + text.charAt(at) + "'");
    }
    try {
      return Double.valueOf(text.substring(start, at));
    } catch (NumberFormatException e) {
      throw error("invalid number");
    }
  }

  private static boolean isNumberChar(char c) {
    // JSON numbers, RFC 8259 section 6
    return c >= '0' && c <= '9' || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E';
  }

  private void skipWhitespace() {
    // JSON whitespace, RFC 8259 section 2
    while (at < text.length()) {
      final char c = text.charAt(at);
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
        return;
      }
      at++;
    }
  }

  private boolean peek(char c) {
    return at < text.length() && text.charAt(at) == c;
  }

  private void expect(char c) {
    skipWhitespace();
    if (!peek(c)) {
      throw error("'" + c + "' expected");
    }
    at++;
  }

  private IllegalArgumentException error(String problem) {
    return new IllegalArgumentException(problem + " at offset " + at);
  }
}
