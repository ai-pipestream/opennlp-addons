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

/** Tests the word window that relaxes the label rule of the SIN and IMEI detectors. */
class PiiLabelWindowTest {

  private static final String SIN = "046 454 286";
  private static final String IMEI = "490154203237518";

  private int sins(PiiExtractor extractor, String text) {
    return extractor.extract(text).size();
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "My SIN is 046 454 286.|1",
      "046 454 286 is my SIN|1",
      "my social insurance number, for the record: 046 454 286|0",
      "social insurance number 046 454 286|1",
      "SIN holders: one two three four 046 454 286|0",
      "The order 046 454 286 shipped|0",
  })
  void testWindowOfThreeWords(String text, int expected) {
    Assertions.assertEquals(expected,
        sins(new CaIdentityPiiExtractor(PiiLabelWindow.of(3)), text));
  }

  @Test
  void testDefaultKeepsTheStrictPrefixRule() {
    Assertions.assertEquals(0, sins(new CaIdentityPiiExtractor(), "My SIN is " + SIN));
    Assertions.assertEquals(1, sins(new CaIdentityPiiExtractor(), "SIN: " + SIN));
  }

  @Test
  void testExtraLabels() {
    final PiiLabelWindow window = PiiLabelWindow.of(3).withLabels("NAS", "numéro d'assurance");

    Assertions.assertEquals(1, sins(new CaIdentityPiiExtractor(window), "Mon NAS: " + SIN));
    Assertions.assertEquals(1,
        sins(new CaIdentityPiiExtractor(window), "le numéro d'assurance " + SIN));
    Assertions.assertEquals(1, sins(new CaIdentityPiiExtractor(window), "sin " + SIN));
  }

  @Test
  void testLabelsCompareIgnoringCaseAndNeedWholeWords() {
    final PiiExtractor extractor = new CaIdentityPiiExtractor(PiiLabelWindow.of(2));

    Assertions.assertEquals(1, sins(extractor, "the Sin " + SIN));
    Assertions.assertEquals(0, sins(extractor, "basin " + SIN));
  }

  @Test
  void testImeiWindow() {
    final PiiExtractor extractor = new DevicePiiExtractor(PiiLabelWindow.of(4));

    Assertions.assertEquals(1, sins(extractor, "the phone's IMEI number is " + IMEI));
    Assertions.assertEquals(0, sins(new DevicePiiExtractor(), "the phone's IMEI number is " + IMEI));
    Assertions.assertEquals(List.of(PiiMention.TYPE_IMEI),
        extractor.extract("IMEI " + IMEI).stream().map(PiiMention::type).toList());
  }

  /**
   * Checks that a combining mark continues a word, so a Devanagari label counts as one
   * word of the window and matches the same word in the text.
   */
  @Test
  void testCombiningMarksContinueAWord() {
    final PiiExtractor extractor = new CaIdentityPiiExtractor(
        PiiLabelWindow.of(2).withLabels("पहचान"));

    Assertions.assertEquals(1, sins(extractor, "पहचान संख्या " + SIN));
    Assertions.assertEquals(0, sins(extractor, "पहचानें " + SIN));
  }

  /**
   * Checks that each ideograph or Hiragana character is a word of its own, so a Chinese
   * label written without spaces is found when the window covers all of its characters.
   *
   * @param words The window size.
   * @param expected The number of reported SINs.
   */
  @ParameterizedTest
  @CsvSource({"5, 1", "4, 0"})
  void testIdeographsAreWordsOfTheirOwn(int words, int expected) {
    final PiiExtractor extractor = new CaIdentityPiiExtractor(
        PiiLabelWindow.of(words).withLabels("社会保险号"));

    Assertions.assertEquals(expected, sins(extractor, "社会保险号 " + SIN));
    Assertions.assertEquals(expected, sins(extractor, "我的社会保险号：" + SIN));
  }

  @Test
  void testRejectsInvalidArguments() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiLabelWindow.of(0));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> PiiLabelWindow.of(2).withLabels((String) null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> PiiLabelWindow.of(2).withLabels(" "));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> PiiLabelWindow.of(2).withLabels("..."));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new CaIdentityPiiExtractor(null));
    Assertions.assertThrows(IllegalArgumentException.class, () -> new DevicePiiExtractor(null));
  }
}
