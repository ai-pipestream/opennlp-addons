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

package opennlp.tools.coref;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.StringReader;
import java.util.Map;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.coref.Mention.Gender;

class CorefLexiconTest {

  private static Map<String, Gender> parse(String table) throws IOException {
    return CorefLexicon.parseFirstNames(new BufferedReader(new StringReader(table)));
  }

  @Test
  void testParsesNamesWithTheirGenderLetter() throws IOException {
    final Map<String, Gender> names = parse("# comment\n\nalice\tf\nbob\tm\n");
    Assertions.assertEquals(Map.of("alice", Gender.FEMALE, "bob", Gender.MALE), names);
  }

  @Test
  void testBundledTableLoadsAndAnswersLookups() {
    Assertions.assertEquals(Gender.FEMALE, CorefLexicon.firstNameGender("mary"));
    Assertions.assertEquals(Gender.MALE, CorefLexicon.firstNameGender("james"));
    Assertions.assertEquals(Gender.UNKNOWN, CorefLexicon.firstNameGender("acme"));
  }

  /** A line made of Unicode whitespace only is skipped like an empty line, not parsed. */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testSkipsUnicodeBlankLines(String blank) throws IOException {
    Assertions.assertEquals(Map.of("alice", Gender.FEMALE),
        parse("alice\tf\n" + blank + "\n" + blank + blank + "\n"));
  }

  /** A gender letter other than {@code m} or {@code f} is a corrupt table, not a woman. */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "alice\tx|unknown gender letter in first name entry: alice\tx",
      "alice\tM|unknown gender letter in first name entry: alice\tM",
      "alice\tfemale|malformed first name entry: alice\tfemale",
      "'alice\t'|'malformed first name entry: alice\t'",
      "'\tf'|malformed first name entry: \tf",
      "alice f|malformed first name entry: alice f"})
  void testRejectsMalformedEntries(String line, String message) {
    final IllegalStateException e = Assertions.assertThrows(IllegalStateException.class,
        () -> parse(line + "\n"), line);
    Assertions.assertEquals(message, e.getMessage());
  }

  /**
   * Whether a tokenizer keeps the period of an abbreviated title is its own choice, so
   * every title answers the same with and without one trailing period.
   */
  @ParameterizedTest
  @CsvSource({
      "mr, MALE", "mister, MALE", "sir, MALE", "lord, MALE", "king, MALE", "prince, MALE",
      "duke, MALE", "mrs, FEMALE", "ms, FEMALE", "miss, FEMALE", "lady, FEMALE",
      "madam, FEMALE", "queen, FEMALE", "princess, FEMALE", "duchess, FEMALE",
      "dr, UNKNOWN", "doctor, UNKNOWN", "prof, UNKNOWN", "professor, UNKNOWN",
      "president, UNKNOWN", "senator, UNKNOWN", "governor, UNKNOWN", "general, UNKNOWN",
      "captain, UNKNOWN", "judge, UNKNOWN", "rev, UNKNOWN", "st, UNKNOWN"})
  void testTitlesMatchWithAndWithoutATrailingPeriod(String title, Gender gender) {
    for (final String form : new String[] {title, title + "."}) {
      Assertions.assertTrue(CorefLexicon.title(form), form);
      Assertions.assertEquals(gender, CorefLexicon.nounGender(form), form);
    }
  }

  /** Only one trailing period is ignored, and a period alone is no title. */
  @ParameterizedTest
  @ValueSource(strings = {"mr..", ".", "smith.", "m.r", ".mr"})
  void testOtherWordsWithPeriodsAreNoTitles(String word) {
    Assertions.assertFalse(CorefLexicon.title(word), word);
  }

  /** Abbreviated nouns keep their gender and animacy with a trailing period. */
  @ParameterizedTest
  @CsvSource({"mr., MALE, true", "mrs., FEMALE, true", "ms., FEMALE, true",
      "dr., UNKNOWN, true", "man, MALE, true", "table, UNKNOWN, false"})
  void testNounLookupsIgnoreOneTrailingPeriod(String word, Gender gender, boolean animate) {
    Assertions.assertEquals(gender, CorefLexicon.nounGender(word));
    Assertions.assertEquals(animate, CorefLexicon.animateNoun(word));
  }
}
