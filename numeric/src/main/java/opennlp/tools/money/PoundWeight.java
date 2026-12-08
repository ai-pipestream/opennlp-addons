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

package opennlp.tools.money;

import java.util.Set;

import opennlp.tools.extraction.NumberScan;
import opennlp.tools.util.StringUtil;

/**
 * Tells a weight in pounds from an amount of sterling by the words around it.
 *
 * <p>The cues are fixed English word lists, compared case-insensitively: a container
 * or ounce after the word ({@code a 10 pound bag}, {@code 3 pounds 8 ounces}),
 * {@code of} and a commodity ({@code 3 pounds of flour}), {@code in weight},
 * {@code per square inch}, or a weighing or lifting verb before the number
 * ({@code weighs 180 pounds}). {@code lost} before the number is a weight unless a
 * preposition such as {@code at} follows the word, as in {@code lost 50 pounds at the
 * casino}. Everything else is sterling, so {@code 50 pounds of funding} and
 * {@code 20 pounds per hour} stay money.</p>
 */
final class PoundWeight {

  /** Words directly after {@code pound} that make it a weight. */
  private static final Set<String> FOLLOWING = Set.of(
      "bag", "box", "carton", "crate", "ounce", "ounces", "oz", "package", "sack");

  /** Nouns after {@code pounds of} that make it a weight. */
  private static final Set<String> OF_NOUNS = Set.of(
      "apples", "beef", "butter", "cheese", "coal", "coffee", "corn", "equipment", "fat",
      "fish", "flour", "food", "force", "freight", "fruit", "grain", "ice", "iron", "lead",
      "luggage", "meat", "milk", "muscle", "payload", "pork", "potatoes", "pressure", "rice",
      "salt", "sand", "sugar", "thrust", "water", "weight", "wheat", "wood");

  /** Words directly before the number that make {@code pounds} a weight. */
  private static final Set<String> PRECEDING = Set.of(
      "benched", "carried", "carrying", "deadlifted", "gained", "gaining", "heavier", "heavy",
      "lifted", "lifting", "weigh", "weighed", "weighing", "weighs");

  /** Words after {@code lost 50 pounds} that make the loss one of money. */
  private static final Set<String> LOSS_PREPOSITIONS = Set.of(
      "at", "betting", "by", "from", "in", "on", "to");

  /** The ounce units of {@code 3 pounds 8 ounces}. */
  private static final Set<String> OUNCES = Set.of("ounce", "ounces", "oz");

  /** The inch words of {@code per square inch}. */
  private static final Set<String> INCHES = Set.of("in", "inch", "inches");

  /** The longest cue word read, in UTF-16 code units. */
  private static final int MAX_CUE_LENGTH = 12;

  private PoundWeight() {
  }

  /**
   * Decides whether {@code pound} or {@code pounds} ending at {@code end}, behind a number
   * starting at {@code digitStart}, names a weight.
   *
   * @param scan The scanner supplying the word and whitespace rules. Must not be
   *             {@code null}.
   * @param text The text being scanned. Must not be {@code null}.
   * @param digitStart The offset of the first digit of the number.
   * @param end The exclusive end offset of the word {@code pound} or {@code pounds}.
   * @return {@code true} if the words around the mention mark a weight.
   */
  static boolean isWeight(NumberScan scan, CharSequence text, int digitStart, int end) {
    String next = null;
    if (scan.whitespaceAt(text, end)) {
      final int nextStart = end + 1;
      final int nextEnd = scan.wordEnd(text, nextStart, MAX_CUE_LENGTH);
      if (nextEnd > 0) {
        next = lower(text, nextStart, nextEnd);
        if (FOLLOWING.contains(next) || followedBy(scan, text, next, nextEnd)) {
          return true;
        }
      } else if (ouncesAt(scan, text, nextStart)) {
        return true;
      }
    }
    final String previous = wordBefore(scan, text, digitStart);
    if (previous == null) {
      return false;
    }
    if (PRECEDING.contains(previous)) {
      return true;
    }
    return "lost".equals(previous) && (next == null || !LOSS_PREPOSITIONS.contains(next));
  }

  /**
   * Checks the two- and three-word cues that start with the word after {@code pounds}:
   * {@code of flour}, {@code in weight}, and {@code per square inch}.
   *
   * @param scan The scanner supplying the word and whitespace rules.
   * @param text The text being scanned.
   * @param next The lowercase word after {@code pounds}.
   * @param nextEnd The exclusive end offset of that word.
   * @return {@code true} if a weight cue starts with {@code next}.
   */
  private static boolean followedBy(NumberScan scan, CharSequence text, String next,
      int nextEnd) {
    if (!scan.whitespaceAt(text, nextEnd)) {
      return false;
    }
    final int secondStart = nextEnd + 1;
    final int secondEnd = scan.wordEnd(text, secondStart, MAX_CUE_LENGTH);
    if (secondEnd < 0) {
      return false;
    }
    final String second = lower(text, secondStart, secondEnd);
    return switch (next) {
      case "of" -> OF_NOUNS.contains(second);
      case "in" -> "weight".equals(second);
      case "per" -> ("square".equals(second) || "sq".equals(second))
          && inchAt(scan, text, secondEnd);
      default -> false;
    };
  }

  /**
   * Checks for an inch word after one whitespace character, as in {@code per sq in}.
   *
   * @param scan The scanner supplying the word and whitespace rules.
   * @param text The text being scanned.
   * @param index The offset of the whitespace before the candidate word.
   * @return {@code true} if an inch word follows.
   */
  private static boolean inchAt(NumberScan scan, CharSequence text, int index) {
    if (!scan.whitespaceAt(text, index)) {
      return false;
    }
    final int end = scan.wordEnd(text, index + 1, MAX_CUE_LENGTH);
    return end > 0 && INCHES.contains(lower(text, index + 1, end));
  }

  /**
   * Checks for decimal digits of any script and an ounce unit, with or without a space
   * between them, as in {@code 3 pounds 8 ounces}.
   *
   * @param scan The scanner supplying the word and whitespace rules.
   * @param text The text being scanned.
   * @param start The offset of the first candidate digit.
   * @return {@code true} if a count of ounces starts at {@code start}.
   */
  private static boolean ouncesAt(NumberScan scan, CharSequence text, int start) {
    int i = start;
    while (Character.isDigit(scan.codePointAt(text, i))) {
      i += Character.charCount(scan.codePointAt(text, i));
    }
    if (i == start) {
      return false;
    }
    if (scan.whitespaceAt(text, i) && i < text.length()) {
      i++;
    }
    final int end = scan.wordEnd(text, i, MAX_CUE_LENGTH);
    return end > 0 && OUNCES.contains(lower(text, i, end));
  }

  /**
   * Reads the word before a number: an optional minus sign directly before the number is
   * skipped, then at least one whitespace character must separate the word from it.
   *
   * @param scan The scanner supplying the whitespace rule.
   * @param text The text being scanned.
   * @param digitStart The offset of the first digit of the number.
   * @return The lowercase word, or {@code null} when no word stands before the number.
   */
  private static String wordBefore(NumberScan scan, CharSequence text, int digitStart) {
    int i = digitStart;
    if (i > 0 && text.charAt(i - 1) == '-') {
      i--;
    }
    if (i == 0 || !scan.whitespaceAt(text, i - 1)) {
      return null;
    }
    while (i > 0 && scan.whitespaceAt(text, i - 1)) {
      i--;
    }
    final int end = i;
    while (i > 0 && Character.isLetter(Character.codePointBefore(text, i))) {
      i -= Character.charCount(Character.codePointBefore(text, i));
    }
    return i == end ? null : lower(text, i, end);
  }

  /**
   * @param text The text being scanned.
   * @param start The inclusive start offset.
   * @param end The exclusive end offset.
   * @return The text between the offsets, lowercased code point by code point.
   */
  private static String lower(CharSequence text, int start, int end) {
    return StringUtil.toLowerCase(text.subSequence(start, end));
  }
}
