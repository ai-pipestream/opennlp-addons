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

import java.util.List;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Extracts labeled Canadian
 * <a href="https://www.canada.ca/en/employment-social-development/services/sin.html">
 * Social Insurance Number</a> candidates.
 *
 * <p>Accepts 9 ASCII digits, compact or in 3 groups of 3 separated by a single
 * space or hyphen. Both separators must be present and match; any Unicode space
 * separator, such as a no-break space, counts as a space. Candidates must pass the
 * Luhn check, which rejects a zero-only value, and directly follow an ASCII
 * case-insensitive {@code SIN},
 * {@code Social Insurance Number} or {@code Social Insurance No.} label. A label must not
 * continue a Unicode letter or digit. Whitespace and {@code :}, {@code #}, {@code =}
 * or {@code .} may separate the label and value.</p>
 *
 * <p>This detector is opt-in. Format and checksum validation do not establish that a
 * number was issued. The leading digit is not interpreted, since Service Canada documents
 * only that a {@code 9} marks a temporary resident. Normalization removes numeric
 * separators.</p>
 *
 * <p>A {@link PiiLabelWindow} passed to the constructor relaxes the label rule: the label
 * may then appear within a number of words before or after the value.</p>
 *
 * <p>Instances have no per-call state and may be shared between threads.</p>
 *
 * @since 3.0.0
 */
public final class CaIdentityPiiExtractor implements PiiExtractor {

  private static final String[] LABELS =
      {"social insurance number", "social insurance no", "sin"};

  /** Punctuation that may separate the label and the value. */
  private static final String LABEL_PUNCTUATION = ":#=.";

  /** Separators that continue the digit groups when a digit follows. */
  private static final String GROUP_CONTINUATIONS = "- ";

  private static final int DIGITS = 9;
  private static final int GROUP_DIGITS = 3;

  /** The label window, or {@code null} when the label must directly precede the value. */
  private final PiiLabelWindow window;

  /** Initializes an extractor for Canadian Social Insurance Numbers that follow their label. */
  public CaIdentityPiiExtractor() {
    window = null;
  }

  /**
   * Initializes an extractor for Canadian Social Insurance Numbers that accepts its label
   * within a word window before or after the value.
   *
   * @param window The label window. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code window} is {@code null}.
   */
  public CaIdentityPiiExtractor(PiiLabelWindow window) {
    this.window = ParamChecks.requireNonNullArg(window, "window");
  }

  /**
   * {@inheritDoc}
   *
   * <p>Reports one mention per labeled, checksum-valid SIN, in text order.</p>
   */
  @Override
  public List<PiiMention> extract(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final Boundaries boundaries = new Boundaries(text);
    final Hits hits = new Hits();
    for (int i = 0; i < text.length(); i++) {
      if (!StringUtil.isAsciiDigit(text.charAt(i)) || !boundaries.onNumberStart(i)
          || window == null && !boundaries.precededByLabel(i, LABELS, LABEL_PUNCTUATION)) {
        continue;
      }
      final StringBuilder normalized = new StringBuilder(DIGITS);
      final int end = readDigits(text, boundaries, i, normalized);
      if (end < 0 || !Luhn.valid(normalized, DIGITS)
          || window != null && !window.near(text, i, end, LABELS)) {
        continue;
      }
      hits.add(i, end, PiiMention.TYPE_CA_SIN, normalized.toString());
      i = end - 1;
    }
    return hits.resolve();
  }

  /**
   * Parses a compact 9-digit candidate or 3 equal groups with matching separators.
   *
   * @param text The text being scanned.
   * @param boundaries The boundary checks over {@code text}.
   * @param start The first digit.
   * @param normalized The digit collector.
   * @return The exclusive candidate end, or {@code -1} if the form is invalid.
   */
  private int readDigits(CharSequence text, Boundaries boundaries, int start, StringBuilder normalized) {
    int p = start;
    char separator = 0;
    for (int count = 0; count < DIGITS; count++) {
      if (count == GROUP_DIGITS && p < text.length()
          && (text.charAt(p) == '-' || Boundaries.isGroupSpace(text.charAt(p)))) {
        separator = Boundaries.separatorKind(text.charAt(p));
      }
      if (count > 0 && count % GROUP_DIGITS == 0 && separator != 0) {
        if (p >= text.length() || Boundaries.separatorKind(text.charAt(p)) != separator) {
          return -1;
        }
        p++;
      }
      if (p >= text.length() || !StringUtil.isAsciiDigit(text.charAt(p))) {
        return -1;
      }
      normalized.append(text.charAt(p++));
    }
    if (!boundaries.onNumberEnd(p, GROUP_CONTINUATIONS)) {
      return -1;
    }
    return p;
  }
}
