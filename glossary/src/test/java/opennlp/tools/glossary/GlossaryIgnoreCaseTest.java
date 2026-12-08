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

import java.util.List;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

import static opennlp.tools.glossary.GlossaryTestSupport.tokens;
import static org.junit.jupiter.api.Assertions.assertEquals;

/** Checks the case folding of the character and token value matchers that ignore case. */
class GlossaryIgnoreCaseTest {

  /** The identifier every test registers its single term under. */
  private static final String ID = "T";

  /**
   * Matches a term against text that differs from it only in case.
   *
   * @param term The registered term.
   * @param text The text, a case variant of the term.
   */
  @ParameterizedTest(name = "{0} matches {1}")
  @CsvSource(delimiter = '|', value = {
      // Greek has two lowercase forms of capital sigma, medial and final.
      "λόγος|ΛΌΓΟΣ",
      "ΛΌΓΟΣ|λόγος",
      "ΚΑΛΗ ΟΔΟΣ|καλη οδος"
  })
  void testCaseVariantMatches(String term, String text) {
    final List<GlossaryMatch> expected =
        List.of(new GlossaryMatch(new Span(0, text.length()), ID, term));
    assertEquals(expected,
        new AhoCorasickGlossaryMatcher(List.of(new GlossaryEntry(ID, term)), true).match(text));
    assertEquals(expected, new TokenValueGlossaryMatcher(List.of(new GlossaryEntry(ID, term)),
        value -> List.of(StringUtil.splitOnUnicodeWhitespace(value)), true)
        .match(tokens(text, StringUtil.splitOnUnicodeWhitespace(text))));
  }
}
