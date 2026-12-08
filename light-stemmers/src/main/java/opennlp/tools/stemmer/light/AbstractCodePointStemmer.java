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
package opennlp.tools.stemmer.light;

import java.text.Normalizer;

import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Base class of the light and minimal stemmers. It implements the public
 * {@link Stemmer#stem(CharSequence)} contract once: the word is lower-cased with
 * {@link StringUtil#toLowerCase(CharSequence)}, composed to Unicode Normalization Form C,
 * copied into a buffer of code points, stemmed in place by the concrete algorithm via
 * {@link #stem(int[], int)}, and returned as a {@link String}. Lengths, positions and the letters
 * the rules compare are code points, so a supplementary character counts as one letter and a
 * surrogate pair is never split. The buffer helpers the algorithms share work on the filled
 * prefix of that buffer.
 */
abstract class AbstractCodePointStemmer implements Stemmer {

  /**
   * {@inheritDoc}
   *
   * <p>The word may use any case and composed or decomposed accents: it is lower-cased and
   * composed to NFC before the rules apply, so the stem is lower case NFC.</p>
   *
   * @throws IllegalArgumentException Thrown if {@code word} is {@code null}.
   */
  @Override
  public CharSequence stem(CharSequence word) {
    ParamChecks.requireNonNullArg(word, "word");
    final int[] codePoints =
        Normalizer.normalize(StringUtil.toLowerCase(word), Normalizer.Form.NFC)
            .codePoints().toArray();
    return new String(codePoints, 0, stem(codePoints, codePoints.length));
  }

  /**
   * Stems the buffer prefix in place.
   *
   * @param s   The buffer holding the lower case NFC word as code points; the algorithm may
   *            overwrite code points in place.
   * @param len The filled length of the buffer.
   * @return The length of the stem within {@code s}.
   */
  abstract int stem(int[] s, int len);

  /**
   * Checks whether the buffer prefix ends with a suffix.
   *
   * @param s      The buffer.
   * @param len    The filled length of the buffer.
   * @param suffix The suffix to test.
   * @return {@code true} if the first {@code len} code points of {@code s} end with the code
   *         points of {@code suffix}.
   */
  boolean endsWith(int[] s, int len, String suffix) {
    int position = len;
    int index = suffix.length();
    while (index > 0) {
      final int codePoint = suffix.codePointBefore(index);
      position--;
      if (position < 0 || s[position] != codePoint) {
        return false;
      }
      index -= Character.charCount(codePoint);
    }
    return true;
  }

  /**
   * Deletes one code point of the buffer prefix in place.
   *
   * @param s   The buffer.
   * @param pos The position of the code point to delete; must be less than {@code len}.
   * @param len The filled length of the buffer.
   * @return The filled length after the deletion.
   */
  int delete(int[] s, int pos, int len) {
    if (pos < len - 1) {
      System.arraycopy(s, pos + 1, s, pos, len - pos - 1);
    }
    return len - 1;
  }

  /**
   * Checks whether a code point is one of the unaccented vowel letters {@code a}, {@code e},
   * {@code i}, {@code o}, {@code u} or {@code y}, the vowels of the Finnish and Hungarian light
   * stemming rules.
   *
   * @param ch The code point to test.
   * @return {@code true} if {@code ch} is one of the six vowel letters.
   */
  boolean isVowel(int ch) {
    switch (ch) {
      case 'a':
      case 'e':
      case 'i':
      case 'o':
      case 'u':
      case 'y':
        return true;
      default:
        return false;
    }
  }
}
