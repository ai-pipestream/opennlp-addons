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

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

import opennlp.tools.document.Annotation;
import opennlp.tools.stemmer.snowball.SnowballStemmer;
import opennlp.tools.stemmer.snowball.SnowballStemmerFactory;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.TermAnalyzer;

/** Shared analyzer and token fixtures for glossary tests. */
final class GlossaryTestSupport {

  /** Splits a registered term on Unicode whitespace and lower-cases each word. */
  static final Function<String, List<String>> WORDS = term -> {
    final List<String> words = new ArrayList<>();
    for (final String word : StringUtil.splitOnUnicodeWhitespace(term)) {
      words.add(StringUtil.toLowerCase(word));
    }
    return words;
  };

  /** Prevents construction of this test utility. */
  private GlossaryTestSupport() {
  }

  /**
   * Builds an English stemming analyzer with case normalization.
   *
   * @return The analyzer.
   */
  static TermAnalyzer englishStemmingAnalyzer() {
    return TermAnalyzer.builder()
        .caseFold()
        .stem(new SnowballStemmerFactory(SnowballStemmer.ALGORITHM.ENGLISH))
        .build();
  }

  /**
   * Builds one value annotation per whitespace-separated token of a text.
   *
   * @param text The source text.
   * @param values The value of each token, in text order.
   * @return The annotations, each covering its token in {@code text}.
   */
  static List<Annotation<String>> tokens(String text, String... values) {
    final List<Annotation<String>> annotations = new ArrayList<>();
    int start = 0;
    for (final String value : values) {
      while (StringUtil.isUnicodeWhitespace(text.codePointAt(start))) {
        start += Character.charCount(text.codePointAt(start));
      }
      int end = start;
      while (end < text.length() && !StringUtil.isUnicodeWhitespace(text.codePointAt(end))) {
        end += Character.charCount(text.codePointAt(end));
      }
      annotations.add(new Annotation<>(new Span(start, end), value));
      start = end;
    }
    return annotations;
  }
}
