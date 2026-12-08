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
package opennlp.wordnet;

import opennlp.tools.util.StringUtil;
import opennlp.tools.wordnet.WordNetPOS;

/**
 * The part-of-speech tag mapping shared by {@link MorphyLemmatizer} and
 * {@link WordNetAnnotator}: the conventional Penn Treebank prefixes ({@code N}, {@code V},
 * {@code J}, {@code R}), the names {@code ADJ} and {@code ADV}, and the one-letter WordNet codes
 * {@code n}, {@code v}, {@code a}, {@code r}, and {@code s} (satellite, treated as adjective),
 * case-insensitively.
 */
final class PosTagMapping {

  /** Not instantiable. */
  private PosTagMapping() {
  }

  /**
   * Maps a part-of-speech tag to a {@link WordNetPOS}.
   *
   * @param tag The tag to map. Must not be {@code null}.
   * @return The part of speech, or {@code null} when the tag names none.
   */
  static WordNetPOS wordNetPos(String tag) {
    // The Penn Treebank, Universal Dependencies and WordNet tag sets are ASCII; testing the
    // first letter keeps a non-ASCII letter whose capital is ASCII, such as U+017F, unmapped.
    if (tag.isEmpty() || !StringUtil.isAsciiLetter(tag.codePointAt(0))) {
      return null;
    }
    final String upper = StringUtil.toUpperCase(tag);
    if (upper.startsWith("ADJ")) {
      return WordNetPOS.ADJECTIVE;
    }
    if (upper.startsWith("ADV")) {
      return WordNetPOS.ADVERB;
    }
    return switch (upper.charAt(0)) {
      case 'N' -> WordNetPOS.NOUN;
      case 'V' -> WordNetPOS.VERB;
      case 'J' -> WordNetPOS.ADJECTIVE;
      // Codes a and s mean adjective only as one-letter tags; AUX, ADP and the like do not.
      case 'A', 'S' -> tag.length() == 1 ? WordNetPOS.ADJECTIVE : null;
      case 'R' -> WordNetPOS.ADVERB;
      default -> null;
    };
  }
}
