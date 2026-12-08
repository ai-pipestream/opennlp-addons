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

import java.io.IOException;
import java.io.InputStream;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests lemma lookup in lexicons written in several scripts, against the
 * {@code unicode-wn-lmf.xml} fixture: case, whitespace and underscores fold by code point,
 * including supplementary-plane letters, canonically equivalent spellings match, and marks
 * and joiners that change a word stay significant.
 */
class UnicodeLookupTest {

  private static WnLmfResource resource;

  @BeforeAll
  static void load() throws IOException {
    try (InputStream in = UnicodeLookupTest.class.getResourceAsStream("unicode-wn-lmf.xml")) {
      assertNotNull(in, "Fixture unicode-wn-lmf.xml must be on the test classpath");
      resource = WnLmfReader.readResource(in, "unicode-wn-lmf.xml");
    }
  }

  private static LexicalKnowledgeBase lexicon(String id) {
    return resource.lexicon(id).orElseThrow().knowledgeBase();
  }

  /**
   * Finds the lemma of each script from a query spelled differently.
   *
   * @param description What the query varies.
   * @param lexiconId   The lexicon to search.
   * @param query       The query.
   * @param synsetId    The synset the query must find.
   */
  @ParameterizedTest(name = "{0}")
  @CsvSource(delimiter = '|', value = {
      "Greek, title case|t-el|'\u03a3\u03ba\u03cd\u03bb\u03bf\u03c2'|t-el-dog",
      "Greek, underscore|t-el|'\u03b8\u03b1\u03bb\u03ac\u03c3\u03c3\u03b9\u03bf\u03c2_"
          + "\u03b5\u03bb\u03ad\u03c6\u03b1\u03bd\u03c4\u03b1\u03c2'|t-el-seal",
      "Greek, no-break space|t-el|'\u0398\u03b1\u03bb\u03ac\u03c3\u03c3\u03b9\u03bf\u03c2"
          + "\u00a0\u03b5\u03bb\u03ad\u03c6\u03b1\u03bd\u03c4\u03b1\u03c2'|t-el-seal",
      "Russian, capitals|t-ru|'\u0421\u041e\u0411\u0410\u041a\u0410'|t-ru-dog",
      "Russian, em space|t-ru|'\u041c\u043e\u0440\u0441\u043a\u043e"
          + "\u0439\u2003\u0441\u043b\u043e\u043d'|t-ru-seal",
      "Hindi, vowel signs and virama|t-hi|'\u0915\u0941\u0924\u094d\u0924\u093e'|t-hi-dog",
      "Hindi, nukta as a combining mark|t-hi|'\u0915\u093c\u0932\u092e'|t-hi-pen",
      "Japanese, kanji|t-ja|'\u72ac'|t-ja-dog",
      "Japanese, supplementary kanji in ideographic spaces|t-ja|'\u3000\ud867\ude3d\u3000'|t-ja-hokke",
      "Korean, conjoining jamo|t-ko|'\u1100\u1162'|t-ko-dog",
      "Persian, zero width non-joiner|t-fa|'\u06a9\u062a\u0627\u0628"
          + "\u200c\u062e\u0627\u0646\u0647'|t-fa-library",
      "Deseret, capital initial|t-dsrt|'\ud801\udc14\ud801\udc32\ud801\udc40'|t-dsrt-dog",
      "Deseret, capitals|t-dsrt|'\ud801\udc14\ud801\udc0a\ud801\udc18'|t-dsrt-dog",
  })
  void testLookupFindsLemma(String description, String lexiconId, String query,
                            String synsetId) {
    assertEquals(List.of(synsetId), lexicon(lexiconId).lookup(query, WordNetPOS.NOUN).stream()
        .map(Synset::id).toList());
  }

  /**
   * Keeps marks and joiners that change a word significant: lookup does not remove a zero
   * width non-joiner, treat it as a space, or ignore an accent.
   *
   * @param description What the query varies.
   * @param lexiconId   The lexicon to search.
   * @param query       The query that must find nothing.
   */
  @ParameterizedTest(name = "{0}")
  @CsvSource(delimiter = '|', value = {
      "Persian, joined without the non-joiner|t-fa|'\u06a9\u062a\u0627\u0628\u062e\u0627\u0646\u0647'",
      "Persian, space for the non-joiner|t-fa|'\u06a9\u062a\u0627\u0628 \u062e\u0627\u0646\u0647'",
      "Greek, accent left out|t-el|'\u03c3\u03ba\u03c5\u03bb\u03bf\u03c2'",
  })
  void testLookupKeepsSignificantMarks(String description, String lexiconId, String query) {
    assertTrue(lexicon(lexiconId).lookup(query, WordNetPOS.NOUN).isEmpty());
  }

  /** Returns each lemma as the source writes it, without normalizing it. */
  @Test
  void testSynsetKeepsTheWrittenForm() {
    assertEquals(List.of("\u0958\u0932\u092e"),
        lexicon("t-hi").synset("t-hi-pen").orElseThrow().lemmas());
    assertEquals(List.of("\ud867\ude3d"),
        lexicon("t-ja").synset("t-ja-hokke").orElseThrow().lemmas());
  }

  /** Keeps each language's index separate: the Korean lemma is not found in Japanese. */
  @Test
  void testLexiconsKeepSeparateIndexes() {
    assertTrue(lexicon("t-ja").lookup("\uac1c", WordNetPOS.NOUN).isEmpty());
    assertEquals(7, resource.lexicons().size());
  }
}
