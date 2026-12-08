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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * A word window that lets a labeled detector accept its label near a value instead of
 * directly before it, as in {@code My SIN is 046 454 286} or
 * {@code 046 454 286 is my SIN}.
 *
 * <p>Words are runs of Unicode letters, digits and combining marks; a combining mark
 * belongs to the character before it, and a Han ideograph or a Hiragana character is a
 * word of its own, as in the default word boundaries of
 * <a href="https://www.unicode.org/reports/tr29/">Unicode Standard Annex #29</a>. A
 * Chinese label of 5 ideographs therefore needs a window of at least 5 words. A label
 * phrase is found when
 * all of its words appear in order, as consecutive words, among the given number of words
 * before the value or after it. Words compare after code-point lower-casing, independent
 * of the locale. The window counts distance only and does not parse clauses, so a label
 * that belongs to another nearby number still counts; a smaller window reduces that.</p>
 *
 * <p>Detectors constructed without a window keep their strict rule: the label directly
 * precedes the value. Instances are immutable and safe to share between threads.</p>
 *
 * @since 3.0.0
 */
public final class PiiLabelWindow {

  private final int words;
  private final List<String[]> labels;

  /**
   * Creates a window from its parts.
   *
   * @param words The number of words on each side.
   * @param labels The label phrases, each split into lower-cased words.
   */
  private PiiLabelWindow(int words, List<String[]> labels) {
    this.words = words;
    this.labels = labels;
  }

  /**
   * Creates a window of the given number of words on each side of a value.
   *
   * @param words The number of words to inspect before and after the value. Must be
   *              positive.
   * @return The window, using only the detector's own labels.
   * @throws IllegalArgumentException Thrown if {@code words} is not positive.
   */
  public static PiiLabelWindow of(int words) {
    ParamChecks.requirePositive(words, "words");
    return new PiiLabelWindow(words, List.of());
  }

  /**
   * Returns a window that also accepts the given label phrases, in addition to the
   * detector's own labels.
   *
   * @param more The label phrases, such as {@code NAS}. Must not be {@code null} and each
   *             must contain at least one letter or digit.
   * @return The new window.
   * @throws IllegalArgumentException Thrown if {@code more} is {@code null} or contains a
   *         {@code null} label or one without a letter or digit.
   */
  public PiiLabelWindow withLabels(String... more) {
    ParamChecks.requireNonNullArg(more, "labels");
    final List<String[]> combined = new ArrayList<>(labels);
    for (final String label : more) {
      ParamChecks.requireNonNullArg(label, "label");
      final String[] phrase = wordsOf(label);
      if (phrase.length == 0) {
        throw new IllegalArgumentException("label must contain a letter or digit: " + label);
      }
      combined.add(phrase);
    }
    return new PiiLabelWindow(words, List.copyOf(combined));
  }

  /**
   * Tests whether a label phrase occurs within the window around a value.
   *
   * @param text The scanned text.
   * @param start The value's start offset.
   * @param end The value's exclusive end offset.
   * @param own The detector's own label phrases.
   * @return {@code true} if one of {@code own} or the added labels is within the window.
   */
  boolean near(CharSequence text, int start, int end, String[] own) {
    final List<String> before = wordsBefore(text, start);
    final List<String> after = wordsAfter(text, end, words);
    for (final String label : own) {
      final String[] phrase = wordsOf(label);
      if (contains(before, phrase) || contains(after, phrase)) {
        return true;
      }
    }
    for (final String[] phrase : labels) {
      if (contains(before, phrase) || contains(after, phrase)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Collects the lower-cased words before an offset, nearest last.
   *
   * @param text The text.
   * @param start The value start.
   * @return Up to the window size of words, in text order.
   */
  private List<String> wordsBefore(CharSequence text, int start) {
    final List<String> found = new ArrayList<>(words);
    int p = start;
    while (found.size() < words) {
      while (p > 0 && !Boundaries.isWordPart(Character.codePointBefore(text, p))) {
        p -= Character.charCount(Character.codePointBefore(text, p));
      }
      if (p == 0) {
        break;
      }
      final int wordEnd = p;
      do {
        p -= Character.charCount(Character.codePointBefore(text, p));
      } while (!Boundaries.isWordBoundary(text, p));
      found.add(0, StringUtil.toLowerCase(text.subSequence(p, wordEnd)));
    }
    return found;
  }

  /**
   * Collects the lower-cased words after an offset.
   *
   * @param text The text.
   * @param end The value end.
   * @param limit The maximum number of words.
   * @return Up to {@code limit} words, in text order.
   */
  private List<String> wordsAfter(CharSequence text, int end, int limit) {
    final List<String> found = new ArrayList<>();
    int p = end;
    while (found.size() < limit) {
      while (p < text.length() && !Boundaries.isWordPart(Character.codePointAt(text, p))) {
        p += Character.charCount(Character.codePointAt(text, p));
      }
      if (p == text.length()) {
        break;
      }
      final int wordStart = p;
      do {
        p += Character.charCount(Character.codePointAt(text, p));
      } while (!Boundaries.isWordBoundary(text, p));
      found.add(StringUtil.toLowerCase(text.subSequence(wordStart, p)));
    }
    return found;
  }

  /**
   * Splits a label phrase into lower-cased words, by the rules used for the text.
   *
   * @param label The label phrase.
   * @return The words of the phrase; empty if it has no letters, digits or marks.
   */
  private String[] wordsOf(String label) {
    return wordsAfter(label, 0, Integer.MAX_VALUE).toArray(new String[0]);
  }

  /**
   * Tests whether a phrase occurs as consecutive words of a window.
   *
   * @param window The words of the window.
   * @param phrase The words of a label phrase.
   * @return {@code true} if the phrase occurs in order and without gaps.
   */
  private boolean contains(List<String> window, String[] phrase) {
    for (int i = 0; i + phrase.length <= window.size(); i++) {
      if (Arrays.equals(window.subList(i, i + phrase.length).toArray(), phrase)) {
        return true;
      }
    }
    return false;
  }
}
