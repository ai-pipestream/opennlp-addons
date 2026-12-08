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

package opennlp.tools.relation;

import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.NullSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.WhitespaceMode;

/** Tests relation path parsing and trigger validation. */
public class RelationPatternTest {

  private static final char NBSP = (char) 0x00A0;
  private static final char NEL = (char) 0x0085;
  private static final char NNBSP = (char) 0x202F;
  private static final char FIGURE_SPACE = (char) 0x2007;
  private static final char IDEOGRAPHIC_SPACE = (char) 0x3000;
  private static final char LINE_SEPARATOR = (char) 0x2028;
  private static final char PARAGRAPH_SEPARATOR = (char) 0x2029;
  private static final char LINE_TABULATION = (char) 0x000B;
  private static final char FILE_SEPARATOR = (char) 0x001C;
  private static final char GROUP_SEPARATOR = (char) 0x001D;
  private static final char RECORD_SEPARATOR = (char) 0x001E;
  private static final char UNIT_SEPARATOR = (char) 0x001F;

  private static final char FULLWIDTH_LESS_THAN = (char) 0xFF1C;
  private static final char FULLWIDTH_GREATER_THAN = (char) 0xFF1E;

  private static final String DOTTED_CAPITAL_ISTANBUL = "\u0130stanbul";

  private static final String JDK_LOWERCASED_ISTANBUL = "i\u0307stanbul";

  private static final String SHARP_S_STRASSE = "stra\u00DFe";

  private static final String DESERET_CAPITAL_LONG_I = "\uD801\uDC00";

  private static final String DESERET_SMALL_LONG_I = "\uD801\uDC28";

  private static final String TRIGGER_WHITESPACE_MESSAGE = "trigger must not contain"
      + " whitespace, since it is matched against a single token: ";

  @Test
  void testStepsSplitOnAsciiWhitespace() {
    Assertions.assertEquals(List.of("<nsubj", ">obj"),
        new RelationPattern("t", "<nsubj >obj", null).steps());
    Assertions.assertEquals(List.of("<nsubj", ">obj"),
        new RelationPattern("t", "  <nsubj\t>obj  ", null).steps());
  }

  @Test
  void testStepsAreUnmodifiable() {
    final List<String> steps = new RelationPattern("t", "<nsubj >obj", null).steps();

    Assertions.assertThrows(UnsupportedOperationException.class, () -> steps.add(">iobj"));
  }

  @ParameterizedTest
  @ValueSource(chars = {NBSP, NNBSP, FIGURE_SPACE, IDEOGRAPHIC_SPACE, NEL, LINE_SEPARATOR,
      PARAGRAPH_SEPARATOR, LINE_TABULATION, '\f'})
  void testStepsSplitOnUnicodeWhitespace(char space) {
    Assertions.assertEquals(List.of("<nsubj", ">obj"),
        new RelationPattern("t", "<nsubj" + space + ">obj", null).steps());
  }

  @Test
  void testRunsOfMixedWhitespaceSeparateOnce() {
    Assertions.assertEquals(List.of("<nsubj", ">nmod", ">case"),
        new RelationPattern("t",
            NBSP + "<nsubj" + IDEOGRAPHIC_SPACE + " >nmod" + NNBSP + ">case" + NBSP,
            null).steps());
  }

  /**
   * The JDK counts the information separators U+001C to U+001F as whitespace, but they lack
   * the Unicode {@code White_Space} property, so they stay inside a step.
   *
   * @param separator The information separator.
   */
  @ParameterizedTest
  @ValueSource(chars = {FILE_SEPARATOR, GROUP_SEPARATOR, RECORD_SEPARATOR, UNIT_SEPARATOR})
  void testInformationSeparatorsDoNotSeparateSteps(char separator) {
    final String path = "<nsubj" + separator + ">obj";
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern("t", path, null));
    Assertions.assertEquals("not a valid path step: " + path, e.getMessage());

    Assertions.assertEquals(List.of("<a" + separator + "b"),
        new RelationPattern("t", "<a" + separator + "b", null).steps());
  }

  static Stream<Arguments> wellFormedPaths() {
    return Stream.of(
        Arguments.of("<nsubj", List.of("<nsubj")),
        Arguments.of(">obj", List.of(">obj")),
        Arguments.of("<nsubj:pass >obl:tmod", List.of("<nsubj:pass", ">obl:tmod")),
        Arguments.of("<nmod <appos", List.of("<nmod", "<appos")),
        Arguments.of(">appos >nmod", List.of(">appos", ">nmod")),
        Arguments.of("<\u043F\u043E\u0434\u043B >\u0434\u043E\u043F",
            List.of("<\u043F\u043E\u0434\u043B", ">\u0434\u043E\u043F")),
        Arguments.of("<" + DESERET_SMALL_LONG_I, List.of("<" + DESERET_SMALL_LONG_I)));
  }

  @ParameterizedTest
  @MethodSource("wellFormedPaths")
  void testWellFormedPathSteps(String path, List<String> steps) {
    Assertions.assertEquals(steps, new RelationPattern("t", path, null).steps());
  }

  static Stream<Arguments> malformedPaths() {
    return Stream.of(
        Arguments.of("nsubj", "not a valid path step: nsubj"),
        Arguments.of("^nsubj", "not a valid path step: ^nsubj"),
        Arguments.of(FULLWIDTH_LESS_THAN + "nsubj",
            "not a valid path step: " + FULLWIDTH_LESS_THAN + "nsubj"),
        Arguments.of("<nsubj " + FULLWIDTH_GREATER_THAN + "obj",
            "not a valid path step: " + FULLWIDTH_GREATER_THAN + "obj"),
        Arguments.of("<", "not a valid path step: <"),
        Arguments.of("< nsubj", "not a valid path step: <"),
        Arguments.of("<nsubj > obj", "not a valid path step: >"),
        Arguments.of("<nsubj obj", "not a valid path step: obj"),
        Arguments.of("<nsubj>obj", "not a valid path step: <nsubj>obj"),
        Arguments.of("<<nsubj", "not a valid path step: <<nsubj"),
        Arguments.of("<nsubj<", "not a valid path step: <nsubj<"),
        Arguments.of(">obj <nsubj", "up steps must come before down steps: >obj <nsubj"),
        Arguments.of(">obj" + NBSP + "<nsubj",
            "up steps must come before down steps: >obj" + NBSP + "<nsubj"),
        Arguments.of("<nsubj >obj <nmod",
            "up steps must come before down steps: <nsubj >obj <nmod"));
  }

  @ParameterizedTest
  @MethodSource("malformedPaths")
  void testMalformedPathIsRejected(String path, String message) {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern("t", path, null));
    Assertions.assertEquals(message, e.getMessage());
  }

  @ParameterizedTest
  @NullSource
  @ValueSource(strings = {"", " ", "\t\n", "\u00A0", "\u3000"})
  void testBlankPathIsRejected(String path) {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern("t", path, null));
    Assertions.assertEquals("path must not be null or blank", e.getMessage());
  }

  @ParameterizedTest
  @NullSource
  @ValueSource(strings = {"", " ", "\t\n", "\u00A0", "\u3000"})
  void testBlankTypeIsRejected(String type) {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern(type, "<nsubj", null));
    Assertions.assertEquals("type must not be null or blank", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"founded", "istanbul", JDK_LOWERCASED_ISTANBUL, SHARP_S_STRASSE,
      DESERET_SMALL_LONG_I, "acquired-by", "\u00E9tabli"})
  void testLowercasedTriggerIsAccepted(String trigger) {
    Assertions.assertEquals(trigger, new RelationPattern("t", "<nsubj", trigger).trigger());
  }

  /**
   * The trigger must be unchanged by {@code StringUtil.toLowerCase}: the dotted capital I
   * and a supplementary capital letter are rejected like ASCII capitals.
   *
   * @param trigger The trigger that is not lowercased.
   */
  @ParameterizedTest
  @ValueSource(strings = {"Founded", "FOUNDED", DOTTED_CAPITAL_ISTANBUL, "STRASSE",
      DESERET_CAPITAL_LONG_I, "\u00C9tabli"})
  void testTriggerThatIsNotLowercasedIsRejected(String trigger) {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern("t", "<nsubj", trigger));
    Assertions.assertEquals("trigger must be lowercased, but was: " + trigger,
        e.getMessage());
  }

  @Test
  void testEmptyTriggerIsRejected() {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern("t", "<nsubj", ""));
    Assertions.assertEquals("trigger must not be blank", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"new york", " founded", "founded\u00A0", "\u00A0founded", " ",
      "\u00A0", "founded\u0085", "new\u3000york"})
  void testTriggerContainingWhitespaceIsRejected(String trigger) {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new RelationPattern("t", "<nsubj", trigger));
    Assertions.assertEquals(TRIGGER_WHITESPACE_MESSAGE + trigger, e.getMessage());
  }

  /**
   * Blank and whitespace checks follow the Unicode White_Space property whatever
   * {@link WhitespaceMode} the process runs in. U+0085 is the probe: it has the property but is
   * neither a JDK whitespace nor a space separator, so under the legacy mode only a
   * mode-independent check splits on it or rejects it.
   *
   * @param space The whitespace character.
   */
  @ParameterizedTest
  @ValueSource(chars = {NBSP, IDEOGRAPHIC_SPACE, LINE_SEPARATOR, NEL})
  void testWhitespaceChecksDoNotDependOnTheWhitespaceMode(char space) {
    WhitespaceMode.setActive(WhitespaceMode.LEGACY);
    try {
      Assertions.assertEquals(List.of("<nsubj", ">obj"),
          new RelationPattern("t", "<nsubj" + space + ">obj", null).steps());
      Assertions.assertEquals("path must not be null or blank", Assertions.assertThrows(
          IllegalArgumentException.class,
          () -> new RelationPattern("t", String.valueOf(space), null)).getMessage());
      Assertions.assertEquals("type must not be null or blank", Assertions.assertThrows(
          IllegalArgumentException.class,
          () -> new RelationPattern(String.valueOf(space), "<nsubj", null)).getMessage());
      Assertions.assertEquals(TRIGGER_WHITESPACE_MESSAGE + "founded" + space,
          Assertions.assertThrows(IllegalArgumentException.class,
              () -> new RelationPattern("t", "<nsubj", "founded" + space)).getMessage());
      Assertions.assertEquals("type must not be null or blank", Assertions.assertThrows(
          IllegalArgumentException.class,
          () -> new RelationMention(String.valueOf(space), 0, 1)).getMessage());
    } finally {
      WhitespaceMode.reset();
    }
  }

  @Test
  void testThreeArgumentPatternHasNoEntityTypes() {
    final RelationPattern pattern = new RelationPattern("t", "<nsubj >obj", null);

    Assertions.assertNull(pattern.subjectType());
    Assertions.assertNull(pattern.objectType());
    Assertions.assertEquals(new RelationPattern("t", "<nsubj >obj", null, null, null),
        pattern);
  }

  @ParameterizedTest
  @ValueSource(strings = {"", " ", "\u00A0"})
  void testBlankSubjectTypeIsRejected(String blank) {
    final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
        () -> new RelationPattern("t", "<nsubj >obj", null, blank, null));
    Assertions.assertEquals("subjectType must not be blank", e.getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"", " ", "\u00A0"})
  void testBlankObjectTypeIsRejected(String blank) {
    final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
        () -> new RelationPattern("t", "<nsubj >obj", null, null, blank));
    Assertions.assertEquals("objectType must not be blank", e.getMessage());
  }
}
