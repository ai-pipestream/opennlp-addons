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

package opennlp.tools.artifacts;

import java.util.ArrayList;
import java.util.List;

import opennlp.tools.util.Span;

/**
 * Finds mojibake in runs: a maximal run of non-ASCII characters that Windows-1252, with
 * the ISO-8859-1 fallback for the C1 controls, can encode, and whose bytes form one or
 * more UTF-8 sequences that RFC 3629 allows. Such a run is most likely UTF-8 that was
 * decoded with the single-byte code page; it is a heuristic, not proof.
 *
 * <p>A run that holds a single sequence must also pass
 * {@link Utf8Images#acceptsSingle(CharSequence, int, int, int)}, so a word that ends in an
 * accented letter before a quote or a no-break space is not reported.</p>
 */
final class MojibakeRuns {

  /** The decoded value of a run that holds more than one sequence. */
  private static final int SEVERAL = -1;

  /** The decoded value of a run whose bytes are not UTF-8. */
  private static final int INVALID = -2;

  private MojibakeRuns() {
  }

  /**
   * Reports each run whose bytes are UTF-8.
   *
   * @param text The text to scan.
   * @param type The artifact type to report.
   * @return The ordered findings.
   */
  static List<TextArtifact> scan(CharSequence text, String type) {
    final List<TextArtifact> found = new ArrayList<>();
    final int length = text.length();
    int i = 0;
    while (i < length) {
      if (CodePages.windows1252(text.charAt(i)) < 0x80) {
        i++;
        continue;
      }
      final int start = i;
      while (i < length && CodePages.windows1252(text.charAt(i)) >= 0x80) {
        i++;
      }
      final int decoded = decode(text, start, i);
      if (decoded == SEVERAL || (decoded >= 0 && Utf8Images.acceptsSingle(text, start,
          Utf8Images.continuations(CodePages.windows1252(text.charAt(start))), decoded))) {
        found.add(new TextArtifact(new Span(start, i), type));
      }
    }
    return found;
  }

  /**
   * Decodes the bytes of a run of high characters as UTF-8.
   *
   * @param text The source text.
   * @param start The run start.
   * @param end The run end.
   * @return The scalar value when the run is one sequence, {@link #SEVERAL} when it is
   *         more than one, or {@link #INVALID} when the bytes are not UTF-8.
   */
  private static int decode(CharSequence text, int start, int end) {
    int scalar = INVALID;
    int i = start;
    while (i < end) {
      final int lead = CodePages.windows1252(text.charAt(i));
      final int continuations = Utf8Images.continuations(lead);
      if (continuations == 0 || i + continuations >= end) {
        return INVALID;
      }
      int value = Utf8Images.leadBits(lead, continuations);
      for (int k = 1; k <= continuations; k++) {
        final int continuation = CodePages.windows1252(text.charAt(i + k));
        if (!Utf8Images.isContinuation(continuation)) {
          return INVALID;
        }
        value = Utf8Images.append(value, continuation);
      }
      if (!Utf8Images.isScalar(continuations, value)) {
        return INVALID;
      }
      scalar = i == start ? value : SEVERAL;
      i += 1 + continuations;
    }
    return scalar;
  }
}
