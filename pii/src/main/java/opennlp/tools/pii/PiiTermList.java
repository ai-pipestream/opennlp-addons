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

package opennlp.tools.pii;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.List;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Reads term lists for {@link PiiAllowList} and {@link DenyListPiiExtractor}.
 *
 * <p>A list has one term per line. A leading byte order mark is removed, surrounding
 * Unicode whitespace is trimmed, and blank lines and lines starting with {@code #} are
 * skipped. Lists are always supplied by the caller; none are bundled.</p>
 *
 * @since 3.0.0
 */
public final class PiiTermList {

  /** Prevents instantiation; the class only has static methods. */
  private PiiTermList() {
  }

  /**
   * Reads the terms of a list.
   *
   * @param reader The list text, for example a UTF-8 file reader. Must not be
   *               {@code null}. It is read to the end but not closed.
   * @return The terms, in file order.
   * @throws IllegalArgumentException Thrown if {@code reader} is {@code null}.
   * @throws IOException Thrown if reading fails.
   */
  public static List<String> read(Reader reader) throws IOException {
    ParamChecks.requireNonNullArg(reader, "reader");
    final BufferedReader lines = new BufferedReader(reader);
    final List<String> terms = new ArrayList<>();
    String line = lines.readLine();
    if (line != null) {
      line = StringUtil.stripByteOrderMark(line);
    }
    while (line != null) {
      final String term = StringUtil.trimUnicodeWhitespace(line);
      if (!term.isEmpty() && term.charAt(0) != '#') {
        terms.add(term);
      }
      line = lines.readLine();
    }
    return terms;
  }
}
