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
package opennlp.embeddings.corpus;

import opennlp.tools.util.StringUtil;

/**
 * The rule for a text cell of the dictionary and vocabulary TSV files: a cell must survive a
 * UTF-8 write and a line-by-line, tab-separated read unchanged.
 */
final class TsvCells {

  /** Not instantiable. */
  private TsvCells() {
  }

  /**
   * Validates one text cell.
   *
   * @param value The cell value.
   * @param name  The component name used in error messages.
   * @return The value.
   * @throws IllegalArgumentException Thrown if the value is {@code null} or blank, contains a
   *     tab, carriage return or line feed, or contains an unpaired surrogate, which UTF-8 cannot
   *     encode.
   */
  static String require(String value, String name) {
    if (value == null) {
      throw new IllegalArgumentException(name + " must not be null");
    }
    if (StringUtil.isUnicodeBlank(value)) {
      throw new IllegalArgumentException(name + " must not be blank");
    }
    if (value.indexOf('\t') >= 0 || value.indexOf('\n') >= 0 || value.indexOf('\r') >= 0) {
      throw new IllegalArgumentException(
          name + " must not contain a tab, carriage return, or line feed");
    }
    for (int i = 0; i < value.length(); ) {
      final int c = value.codePointAt(i);
      if (StringUtil.isUnpairedSurrogate(c)) {
        throw new IllegalArgumentException(name + " must not contain an unpaired surrogate");
      }
      i += Character.charCount(c);
    }
    return value;
  }
}
