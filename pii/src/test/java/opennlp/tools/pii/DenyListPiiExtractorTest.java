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

import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.util.Span;

/** Tests word-bounded deny-list matching. */
class DenyListPiiExtractorTest {

  private static final String TYPE = "codename";

  private List<String> found(DenyListPiiExtractor extractor, String text) {
    return extractor.extract(text).stream()
        .map(m -> text.substring(m.span().getStart(), m.span().getEnd())).toList();
  }

  @Test
  void testReportsTermsAtWordBoundaries() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("Bluebird", "Project Atlas"));
    final String text = "Bluebird met Project Atlas, not Bluebirds or xBluebird.";

    final List<PiiMention> mentions = extractor.extract(text);

    Assertions.assertEquals(List.of("Bluebird", "Project Atlas"), found(extractor, text));
    Assertions.assertEquals(new PiiMention(new Span(0, 8), TYPE, "Bluebird"), mentions.get(0));
    Assertions.assertEquals("Project Atlas", mentions.get(1).normalized());
  }

  @Test
  void testPrefersTheLongestTermAtAPosition() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("Atlas", "Atlas Prime", "Prime"));

    Assertions.assertEquals(List.of("Atlas Prime"), found(extractor, "Atlas Prime"));
    Assertions.assertEquals(List.of("Atlas", "Prime"), found(extractor, "Atlas Primer Prime"));
  }

  @Test
  void testIgnoringCaseKeepsOriginalOffsets() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("İstanbul Office", "ÆON"), true);
    final String text = "the i̇stanbul office and æon, İSTANBUL OFFICE";

    final List<PiiMention> mentions = extractor.extract(text);

    Assertions.assertEquals(List.of("æon", "İSTANBUL OFFICE"), found(extractor, text));
    Assertions.assertEquals("ÆON", mentions.get(0).normalized());
  }

  @Test
  void testCaseSensitiveByDefault() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of("Atlas"));

    Assertions.assertTrue(extractor.extract("atlas ATLAS").isEmpty());
  }

  @Test
  void testSupplementaryCharactersAndEmptyText() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of("𝕒𝕓"));

    Assertions.assertEquals(List.of("𝕒𝕓"), found(extractor, "x 𝕒𝕓 y"));
    Assertions.assertTrue(extractor.extract("").isEmpty());
  }

  /**
   * Checks that a combining mark continues the word before it, so a term does not match
   * the start of a longer Devanagari word or a letter with a combining accent.
   *
   * @param term The term.
   * @param text The text.
   * @param expected The matched text, or an empty string for no match.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "राम|रामायण पढ़ो|''",
      "राम|राम और सीता|राम",
      "Jose|Jose\u0301 Garcia|''",
      "Jose|Jose Garcia|Jose",
  })
  void testCombiningMarksContinueAWord(String term, String text, String expected) {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of(term));

    Assertions.assertEquals(expected.isEmpty() ? List.of() : List.of(expected),
        found(extractor, text));
  }

  /**
   * Checks that ideographs and Hiragana are words of their own, as in the default word
   * boundaries of Unicode Standard Annex 29, so a term is found in Chinese or Japanese
   * text written without spaces, while Katakana and Hangul runs stay whole words.
   *
   * @param term The term.
   * @param text The text.
   * @param expected The matched text, or an empty string for no match.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "王伟|我叫王伟。|王伟",
      "田中|田中さんは来ました|田中",
      "スミス|スミスさん|スミス",
      "スミス|スミスソン|''",
      "철수|철수가 왔다|''",
      "Bluebird|Bluebird的计划|Bluebird",
  })
  void testIdeographsAndHiraganaAreWordsOfTheirOwn(String term, String text, String expected) {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of(term));

    Assertions.assertEquals(expected.isEmpty() ? List.of() : List.of(expected),
        found(extractor, text));
  }

  /**
   * Checks that only a term edge that is a letter, digit or mark needs a word boundary,
   * so a term that starts or ends with punctuation matches next to a word.
   */
  @Test
  void testPunctuationAtATermEdgeNeedsNoBoundary() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("@corp.example", "#internal", "Atlas"));

    Assertions.assertEquals(List.of("@corp.example", "#internal"),
        found(extractor, "mail jane@corp.example, tag release#internal, not Atlases"));
    Assertions.assertEquals(new Span(9, 22),
        extractor.extract("mail jane@corp.example").getFirst().span());
  }

  /** Checks that a term ending inside a surrogate pair does not match half a character. */
  @Test
  void testTermEndingInsideASurrogatePairDoesNotMatch() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of("x\uD835"));

    Assertions.assertTrue(extractor.extract("x𝕒 y").isEmpty());
  }

  @Test
  void testRejectsInvalidArguments() {
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(" ", List.of("a")));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, List.of()));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, List.of(" ")));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, List.of("a")).extract(null));
  }
}
