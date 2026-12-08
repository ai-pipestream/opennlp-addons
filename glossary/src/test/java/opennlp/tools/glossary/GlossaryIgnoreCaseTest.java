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
      "ΚΑΛΗ ΟΔΟΣ|καλη οδος",
      // Capital I with dot above lowercases to i.
      "\u0130STANBUL|istanbul",
      "istanbul|\u0130STANBUL",
      // Capital sharp s lowercases to sharp s.
      "stra\u00DFe|STRA\u1E9EE",
      // Long s, the micro sign, and the Kelvin sign fold with s, mu, and k.
      "Me\u017F\u017Fe|MESSE",
      "5 \u00B5g|5 \u03BCG",
      "300 \u212A|300 k",
      // Deseret, outside the Basic Multilingual Plane.
      "\uD801\uDC28\uD801\uDC29|\uD801\uDC00\uD801\uDC01",
      // A combining mark matches itself after a folded base letter.
      "cafe\u0301|CAFE\u0301"
  })
  void testCaseVariantMatches(String term, String text) {
    assertEquals(List.of(new GlossaryMatch(new Span(0, text.length()), ID, term)),
        characterMatches(term, text));
    assertEquals(List.of(new GlossaryMatch(new Span(0, text.length()), ID, term)),
        tokenValueMatches(term, text));
  }

  /**
   * Does not match a term against text that differs from it in more than case.
   *
   * @param term The registered term.
   * @param text The text, which a locale rule, a one-to-many fold, or canonical
   *             composition would equate with the term.
   */
  @ParameterizedTest(name = "{0} does not match {1}")
  @CsvSource(delimiter = '|', value = {
      // Dotless i is a letter of its own; Turkish capitals need a locale rule.
      "\u0131rmak|IRMAK",
      "\u0131rmak|irmak",
      "IRMAK|\u0131rmak",
      // Sharp s to ss expands one character into two.
      "stra\u00DFe|STRASSE",
      // Precomposed and decomposed e with acute accent are canonical equivalents.
      "caf\u00E9|CAFE\u0301"
  })
  void testOtherDifferencesDoNotMatch(String term, String text) {
    assertEquals(List.of(), characterMatches(term, text));
    assertEquals(List.of(), tokenValueMatches(term, text));
  }

  /**
   * Matches a term with a character matcher that ignores case.
   *
   * @param term The registered term.
   * @param text The text to search.
   * @return The matches.
   */
  private List<GlossaryMatch> characterMatches(String term, String text) {
    return new AhoCorasickGlossaryMatcher(List.of(new GlossaryEntry(ID, term)), true)
        .match(text);
  }

  /**
   * Matches a term with a token value matcher that ignores case, over whitespace tokens.
   *
   * @param term The registered term.
   * @param text The text to search.
   * @return The matches.
   */
  private List<GlossaryMatch> tokenValueMatches(String term, String text) {
    return new TokenValueGlossaryMatcher(List.of(new GlossaryEntry(ID, term)),
        value -> List.of(StringUtil.splitOnUnicodeWhitespace(value)), true)
        .match(tokens(text, StringUtil.splitOnUnicodeWhitespace(text)));
  }
}
