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

package opennlp.tools.glossary;

/**
 * How the glossary matchers compare the case of terms and text, one code point at a time.
 *
 * <p>{@link #IGNORE_CASE} compares the lowercase of each code point's uppercase mapping,
 * the per-code-point comparison of {@link String#equalsIgnoreCase(String)}. Unlike plain
 * lowercasing, it equates every lowercase form of a capital letter, as Unicode simple case
 * folding does: Greek final sigma with medial sigma, long s with s, the micro sign with mu.
 * Dotless i is kept apart from i, as Unicode case folding keeps it, although its uppercase
 * is the Latin capital I. Capital I with dot above compares equal to i, its lowercase
 * mapping. Locale rules such as the Turkish dotted and dotless i pairs, and folds that
 * expand one character into several, such as sharp s to {@code ss}, are not applied. No
 * fold changes the UTF-16 length of a code point, so offsets are kept.</p>
 */
enum CaseComparison {

  /** Compares code points exactly. */
  EXACT {
    /** {@inheritDoc} */
    @Override
    int fold(int codePoint) {
      return codePoint;
    }

    /** {@inheritDoc} */
    @Override
    String fold(CharSequence value) {
      return value.toString();
    }
  },

  /** Compares code points regardless of case. */
  IGNORE_CASE {
    /** {@inheritDoc} */
    @Override
    int fold(int codePoint) {
      return codePoint == DOTLESS_I
          ? codePoint : Character.toLowerCase(Character.toUpperCase(codePoint));
    }
  };

  /** Latin small letter dotless i, a letter of its own that case folding keeps apart from i. */
  private static final int DOTLESS_I = 0x0131;

  /**
   * {@return the comparison for a matcher's case setting}
   *
   * @param ignoreCase Whether the matcher ignores case.
   */
  static CaseComparison of(boolean ignoreCase) {
    return ignoreCase ? IGNORE_CASE : EXACT;
  }

  /**
   * Folds one code point for comparison.
   *
   * @param codePoint The code point.
   * @return The code point that represents its case variants.
   */
  abstract int fold(int codePoint);

  /**
   * Folds a value code point by code point for comparison.
   *
   * @param value The value. Must not be {@code null}.
   * @return The folded value, of the same length.
   */
  String fold(CharSequence value) {
    final StringBuilder folded = new StringBuilder(value.length());
    value.codePoints().forEach(codePoint -> folded.appendCodePoint(fold(codePoint)));
    return folded.toString();
  }
}
