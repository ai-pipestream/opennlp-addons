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

import opennlp.tools.commons.Internal;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;

/**
 * The JSON reader and string quoter of this module, opened to its other packages so that every
 * file it reads or writes goes through one implementation.
 */
@Internal
public final class JsonText {

  /** Not instantiable. */
  private JsonText() {
  }

  /**
   * Parses one complete JSON value. An object becomes a {@link java.util.Map} in input order, an
   * array a {@link java.util.List}, a number a {@link Long} when it is an integer and a finite
   * {@link Double} otherwise, and the literals a {@link Boolean} or {@code null}.
   *
   * @param text      The JSON text. Must not be {@code null}.
   * @param inputName What the text is, for error messages. Must not be {@code null}.
   * @return The parsed value; {@code null} for the JSON {@code null} literal.
   * @throws IllegalArgumentException Thrown if an argument is {@code null}.
   * @throws InvalidFormatException Thrown if the text is not exactly one well-formed JSON value.
   */
  public static Object parse(String text, String inputName) throws InvalidFormatException {
    ParamChecks.requireNonNullArg(text, "text");
    ParamChecks.requireNonNullArg(inputName, "inputName");
    final JsonCursor cursor = new JsonCursor(text, inputName);
    final Object value = cursor.parseValue();
    cursor.requireEnd("Trailing content after the JSON value");
    return value;
  }

  /**
   * {@return {@code value} as a JSON string literal, quoted and escaped}
   *
   * @param value The text to quote. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code value} is {@code null}.
   */
  public static String quote(CharSequence value) {
    ParamChecks.requireNonNullArg(value, "value");
    return JsonStrings.quote(value);
  }
}
