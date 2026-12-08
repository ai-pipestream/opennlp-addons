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

package opennlp.tools.postag.neural;

import java.util.List;

import opennlp.tools.util.StringUtil;

/**
 * The symbolic feature template of the feedforward tagger: a five word window, two
 * suffixes and three word shapes around the position, and the two previously assigned
 * tags. An instance holds one sentence, with every token lowercased and classified
 * once, and extracts the features of each of its positions.
 *
 * <p>The words of the window are passed on as written; {@link FeedforwardPOSModel}
 * lowercases them for its vocabulary. The suffixes are taken from the lowercased word
 * and count code points. A shape sorts a word into one of six classes by whether it
 * holds letters and digits and by the case of its letters, also by code point:
 * {@link Character#isLetter(int)}, {@link Character#isDigit(int)} and
 * {@link Character#isUpperCase(int)} decide, so letters and digits of every script
 * count, and a title-case letter or a letter without case counts as not uppercase.</p>
 */
final class FeedforwardPOSContext {

  /** How many words to either side of the position the window reaches. */
  static final int WINDOW_RADIUS = 2;

  /** Word window positions: {@link #WINDOW_RADIUS} left, the word itself, as many right. */
  static final int WORD_SLOTS = 2 * WINDOW_RADIUS + 1;

  /** Suffix slots: the last two and last three characters of the word. */
  static final int SUFFIX_SLOTS = 2;

  /** Shape slots: the previous, current, and next word's shape. */
  static final int SHAPE_SLOTS = 3;

  /** Tag slots: the two previously assigned tags. */
  static final int TAG_SLOTS = 2;

  /** The total number of feature slots. */
  static final int SLOTS = WORD_SLOTS + SUFFIX_SLOTS + SHAPE_SLOTS + TAG_SLOTS;

  /**
   * Pretrained-vector window positions, spanning the same window as the word slots.
   * Only models trained with word vectors carry this block; it follows the learned
   * slots in the input layer.
   */
  static final int PRETRAINED_SLOTS = WORD_SLOTS;

  /** The length of the shorter of the two suffix features. */
  static final int SHORT_SUFFIX_LENGTH = 2;

  /** The length of the longer of the two suffix features. */
  static final int LONG_SUFFIX_LENGTH = 3;

  /**
   * The shape of a word with a letter and no digit that is neither all caps nor
   * capitalized, such as {@code dog}, {@code hello-world} or {@code iPhone}.
   */
  static final String SHAPE_LOWER = "*lower*";

  /**
   * The shape of a word with a letter and no digit whose first character is uppercase
   * and whose letters are not all uppercase, such as {@code Paris} or {@code Mr.}.
   */
  static final String SHAPE_CAP = "*cap*";

  /**
   * The shape of a word with a letter and no digit whose letters are all uppercase,
   * such as {@code USA} or {@code U.S.}.
   */
  static final String SHAPE_ALLCAPS = "*allcaps*";

  /** The shape of a word with a digit and no letter, such as {@code 2020} or {@code 1,000}. */
  static final String SHAPE_DIGIT = "*digit*";

  /** The shape of a word with both a letter and a digit, such as {@code B2B}. */
  static final String SHAPE_ALNUM = "*alnum*";

  /**
   * The shape of a word with neither a letter nor a digit, such as {@code --} or the
   * empty word.
   */
  static final String SHAPE_OTHER = "*other*";

  /** Every shape {@link #shape(String)} can return, in a fixed order. */
  static final List<String> SHAPES = List.of(SHAPE_LOWER, SHAPE_CAP, SHAPE_ALLCAPS,
      SHAPE_DIGIT, SHAPE_ALNUM, SHAPE_OTHER);

  /** The sentence tokens, as written. */
  private final String[] sentence;

  /** The lowercased tokens, which the suffixes are taken from. */
  private final String[] lowered;

  /** The shape of every token. */
  private final String[] shapes;

  /**
   * Prepares the features of one sentence, lowercasing and classifying every token
   * once.
   *
   * @param sentence The sentence tokens. Must not be {@code null} or contain
   *                 {@code null}. Not copied.
   */
  FeedforwardPOSContext(String[] sentence) {
    this.sentence = sentence;
    this.lowered = new String[sentence.length];
    this.shapes = new String[sentence.length];
    for (int i = 0; i < sentence.length; i++) {
      lowered[i] = StringUtil.toLowerCase(sentence[i]);
      shapes[i] = shape(sentence[i]);
    }
  }

  /**
   * Extracts the symbolic features for one position.
   *
   * @param index The position to tag, in {@code [0, sentence.length)}.
   * @param previousTag The tag assigned at {@code index - 1}, or {@code null} at the
   *                    sentence start.
   * @param beforePreviousTag The tag assigned at {@code index - 2}, or {@code null}.
   * @return One symbol per slot; {@code null} marks positions outside the sentence.
   *         Never {@code null}.
   */
  String[] extract(int index, String previousTag, String beforePreviousTag) {
    final String[] symbols = new String[SLOTS];
    int slot = 0;
    for (int offset = -WINDOW_RADIUS; offset <= WINDOW_RADIUS; offset++) {
      final int position = index + offset;
      symbols[slot++] =
          position >= 0 && position < sentence.length ? sentence[position] : null;
    }
    symbols[slot++] = suffix(lowered[index], SHORT_SUFFIX_LENGTH);
    symbols[slot++] = suffix(lowered[index], LONG_SUFFIX_LENGTH);
    symbols[slot++] = index > 0 ? shapes[index - 1] : null;
    symbols[slot++] = shapes[index];
    symbols[slot++] = index + 1 < sentence.length ? shapes[index + 1] : null;
    symbols[slot++] = previousTag;
    symbols[slot] = beforePreviousTag;
    return symbols;
  }

  /**
   * Takes the trailing code points of a word.
   *
   * @param word The lowercased word.
   * @param length The suffix length in code points.
   * @return The suffix, or the whole word when it is shorter. Never {@code null}.
   */
  static String suffix(String word, int length) {
    final int codePoints = word.codePointCount(0, word.length());
    if (codePoints <= length) {
      return word;
    }
    return word.substring(word.offsetByCodePoints(word.length(), -length));
  }

  /**
   * Classifies a word's surface shape by code point. A word with both a letter and a
   * digit is {@link #SHAPE_ALNUM}, one with only digits {@link #SHAPE_DIGIT}, and one
   * with neither {@link #SHAPE_OTHER}. A word with letters is {@link #SHAPE_ALLCAPS} if
   * every letter is uppercase, otherwise {@link #SHAPE_CAP} if its first character is
   * uppercase, and otherwise {@link #SHAPE_LOWER}.
   *
   * @param word The word. Must not be {@code null}.
   * @return One of {@link #SHAPES}. Never {@code null}.
   */
  static String shape(String word) {
    boolean letter = false;
    boolean digit = false;
    boolean upper = false;
    boolean lower = false;
    for (int i = 0; i < word.length(); ) {
      final int c = word.codePointAt(i);
      i += Character.charCount(c);
      if (Character.isDigit(c)) {
        digit = true;
      } else if (Character.isLetter(c)) {
        letter = true;
        if (Character.isUpperCase(c)) {
          upper = true;
        } else {
          lower = true;
        }
      }
    }
    if (letter && digit) {
      return SHAPE_ALNUM;
    }
    if (digit) {
      return SHAPE_DIGIT;
    }
    if (!letter) {
      return SHAPE_OTHER;
    }
    if (upper && !lower) {
      return SHAPE_ALLCAPS;
    }
    if (Character.isUpperCase(word.codePointAt(0))) {
      return SHAPE_CAP;
    }
    return SHAPE_LOWER;
  }
}
