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

import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.util.ParamChecks;

/**
 * Base class of the light and minimal stemmers. It implements the public
 * {@link Stemmer#stem(CharSequence)} contract once: the word is validated, copied into a
 * {@code char[]} buffer, stemmed in place by the concrete algorithm via {@link #stem(char[], int)},
 * and returned as a {@link String} of the resulting length. The buffer helpers the algorithms
 * share work on the filled prefix of that buffer.
 */
abstract class AbstractCharArrayStemmer implements Stemmer {

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code word} is {@code null}.
   */
  @Override
  public CharSequence stem(CharSequence word) {
    ParamChecks.requireNonNullArg(word, "word");
    final int length = word.length();
    final char[] buffer = new char[length];
    for (int i = 0; i < length; i++) {
      buffer[i] = word.charAt(i);
    }
    final int stemmedLength = stem(buffer, length);
    return new String(buffer, 0, stemmedLength);
  }

  /**
   * Stems the buffer prefix in place.
   *
   * @param s   The buffer holding the word; the algorithm may overwrite characters in place.
   * @param len The filled length of the buffer.
   * @return The length of the stem within {@code s}.
   */
  abstract int stem(char[] s, int len);

  /**
   * Checks whether the buffer prefix ends with a suffix.
   *
   * @param s      The buffer.
   * @param len    The filled length of the buffer.
   * @param suffix The suffix to test.
   * @return {@code true} if the first {@code len} characters of {@code s} end with
   *         {@code suffix}.
   */
  boolean endsWith(char[] s, int len, String suffix) {
    final int suffixLen = suffix.length();
    if (suffixLen > len) {
      return false;
    }
    for (int i = suffixLen - 1; i >= 0; i--) {
      if (s[len - (suffixLen - i)] != suffix.charAt(i)) {
        return false;
      }
    }
    return true;
  }

  /**
   * Deletes one character of the buffer prefix in place.
   *
   * @param s   The buffer.
   * @param pos The position of the character to delete; must be less than {@code len}.
   * @param len The filled length of the buffer.
   * @return The filled length after the deletion.
   */
  int delete(char[] s, int pos, int len) {
    if (pos < len - 1) {
      System.arraycopy(s, pos + 1, s, pos, len - pos - 1);
    }
    return len - 1;
  }

  /**
   * Checks whether a character is one of the unaccented vowel letters {@code a}, {@code e},
   * {@code i}, {@code o}, {@code u} or {@code y}, the vowels of the Finnish and Hungarian light
   * stemming rules.
   *
   * @param ch The character to test.
   * @return {@code true} if {@code ch} is one of the six vowel letters.
   */
  boolean isVowel(char ch) {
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
