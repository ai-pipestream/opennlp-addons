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

import java.util.Arrays;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * A whole-value wildcard pattern for {@link PiiAllowList}, matched without regular
 * expressions.
 *
 * <p>A glob knows {@code *} (any run of code points, possibly empty), {@code ?} (one code
 * point) and {@code \x} (the literal {@code x}). A shape also knows {@code d} (a Unicode
 * decimal digit), {@code a} (a Unicode letter) and {@code w} (a Unicode letter or digit).
 * Every other code point matches itself.</p>
 *
 * <p>Matching is a two-pointer pass that remembers only the last {@code *}, so its time
 * is bounded by the product of the pattern and value lengths.</p>
 */
final class PiiPattern {

  private static final int ANY_RUN = -1;
  private static final int ANY = -2;
  private static final int DIGIT = -3;
  private static final int LETTER = -4;
  private static final int LETTER_OR_DIGIT = -5;

  private final String spec;
  private final boolean shape;
  private final boolean ignoreCase;
  private final int[] tokens;

  /**
   * Compiles a pattern.
   *
   * @param spec The pattern text. Must not be {@code null} or empty.
   * @param shape {@code true} for a shape, {@code false} for a glob.
   * @param ignoreCase {@code true} to compare literals after lower-casing both sides.
   * @throws IllegalArgumentException Thrown if {@code spec} is {@code null} or empty, or
   *         ends with an unpaired {@code \}.
   */
  PiiPattern(String spec, boolean shape, boolean ignoreCase) {
    ParamChecks.requireNonEmpty(spec, "pattern");
    this.spec = spec;
    this.shape = shape;
    this.ignoreCase = ignoreCase;
    this.tokens = compile(spec);
  }

  /**
   * Returns this pattern with literals compared ignoring case.
   *
   * @return The case-insensitive pattern.
   */
  PiiPattern ignoringCase() {
    return ignoreCase ? this : new PiiPattern(spec, shape, true);
  }

  /**
   * Compiles a pattern into one token per code point, with escapes resolved.
   *
   * @param source The pattern text.
   * @return The tokens: a code point for a literal, or a negative wildcard constant.
   * @throws IllegalArgumentException Thrown if {@code source} ends with an unpaired
   *         {@code \}.
   */
  private int[] compile(String source) {
    final int[] compiled = new int[source.codePointCount(0, source.length())];
    int count = 0;
    for (int i = 0; i < source.length(); ) {
      int cp = source.codePointAt(i);
      i += Character.charCount(cp);
      if (cp == '\\') {
        if (i >= source.length()) {
          throw new IllegalArgumentException("pattern must not end with an unpaired \\: " + spec);
        }
        cp = source.codePointAt(i);
        i += Character.charCount(cp);
        compiled[count++] = literal(cp);
      } else {
        compiled[count++] = token(cp);
      }
    }
    return Arrays.copyOf(compiled, count);
  }

  /**
   * Maps an unescaped pattern code point to its token.
   *
   * @param cp The code point.
   * @return The wildcard constant, or the literal.
   */
  private int token(int cp) {
    if (cp == '*') {
      return ANY_RUN;
    }
    if (cp == '?') {
      return ANY;
    }
    if (shape && cp == 'd') {
      return DIGIT;
    }
    if (shape && cp == 'a') {
      return LETTER;
    }
    if (shape && cp == 'w') {
      return LETTER_OR_DIGIT;
    }
    return literal(cp);
  }

  /**
   * Maps a code point to a literal token, lower-cased when case is ignored.
   *
   * @param cp The code point.
   * @return The literal token.
   */
  private int literal(int cp) {
    return ignoreCase ? StringUtil.toLowerCase(Character.toString(cp)).codePointAt(0) : cp;
  }

  /**
   * Tests whether the whole value matches.
   *
   * @param value The value to test. Must not be {@code null}.
   * @return {@code true} if the pattern matches all of {@code value}.
   */
  boolean matches(CharSequence value) {
    final int[] cps = (ignoreCase ? StringUtil.toLowerCase(value) : value.toString())
        .codePoints().toArray();
    int t = 0;
    int v = 0;
    int star = -1;
    int resume = 0;
    while (v < cps.length) {
      if (t < tokens.length && tokens[t] != ANY_RUN && accepts(tokens[t], cps[v])) {
        t++;
        v++;
      } else if (t < tokens.length && tokens[t] == ANY_RUN) {
        star = t++;
        resume = v;
      } else if (star >= 0) {
        t = star + 1;
        v = ++resume;
      } else {
        return false;
      }
    }
    while (t < tokens.length && tokens[t] == ANY_RUN) {
      t++;
    }
    return t == tokens.length;
  }

  /**
   * Tests whether a token accepts one code point of the value.
   *
   * @param token A token other than {@code ANY_RUN}.
   * @param cp The code point.
   * @return {@code true} if the code point matches.
   */
  private boolean accepts(int token, int cp) {
    return switch (token) {
      case ANY -> true;
      case DIGIT -> Character.isDigit(cp);
      case LETTER -> Character.isLetter(cp);
      case LETTER_OR_DIGIT -> Character.isLetterOrDigit(cp);
      default -> token == cp;
    };
  }
}
