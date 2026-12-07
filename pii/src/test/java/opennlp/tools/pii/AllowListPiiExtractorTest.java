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

/** Tests allow rules and the extractor that applies them. */
class AllowListPiiExtractorTest {

  private static final String TEXT = "Call 555-0100 or mail jane@example.com and bob@corp.org";

  /** Reports the mentions it was built with, whatever the text. */
  private static final class Fixed implements PiiExtractor {

    private final List<PiiMention> mentions;

    private Fixed(List<PiiMention> mentions) {
      this.mentions = mentions;
    }

    @Override
    public List<PiiMention> extract(CharSequence text) {
      return mentions;
    }
  }

  private PiiExtractor delegate() {
    return new Fixed(List.of(
        mention(5, 13, PiiMention.TYPE_PHONE),
        mention(22, 38, PiiMention.TYPE_EMAIL),
        mention(43, 55, PiiMention.TYPE_EMAIL)));
  }

  private PiiMention mention(int start, int end, String type) {
    return new PiiMention(new Span(start, end), type, TEXT.substring(start, end));
  }

  private List<String> covered(PiiExtractor extractor) {
    return extractor.extract(TEXT).stream()
        .map(m -> TEXT.substring(m.span().getStart(), m.span().getEnd())).toList();
  }

  @Test
  void testDropsMentionsWhoseTextIsAnAllowedTerm() {
    final PiiExtractor extractor = new AllowListPiiExtractor(delegate(),
        PiiAllowList.of("555-0100"));

    Assertions.assertEquals(List.of("jane@example.com", "bob@corp.org"), covered(extractor));
  }

  @Test
  void testMatchesTheNormalizedValue() {
    final PiiExtractor extractor = new AllowListPiiExtractor(new Fixed(List.of(
        new PiiMention(new Span(5, 13), PiiMention.TYPE_PHONE, "+15550100"))),
        PiiAllowList.of("+15550100"));

    Assertions.assertTrue(extractor.extract(TEXT).isEmpty());
  }

  @Test
  void testTermsCompareCaseSensitivelyUnlessIgnoringCase() {
    final PiiAllowList sensitive = PiiAllowList.of("JANE@EXAMPLE.COM");

    Assertions.assertEquals(3, new AllowListPiiExtractor(delegate(), sensitive)
        .extract(TEXT).size());
    Assertions.assertEquals(List.of("555-0100", "bob@corp.org"),
        covered(new AllowListPiiExtractor(delegate(), sensitive.ignoringCase())));
  }

  @Test
  void testGlobAndShapeRules() {
    final PiiAllowList list = PiiAllowList.of()
        .withGlob("*@example.com")
        .withShape("ddd-0100");

    Assertions.assertEquals(List.of("bob@corp.org"),
        covered(new AllowListPiiExtractor(delegate(), list)));
  }

  @Test
  void testTypeScopeLeavesOtherTypes() {
    final PiiAllowList list = PiiAllowList.of().withGlob("*").forTypes(PiiMention.TYPE_EMAIL);

    Assertions.assertEquals(List.of("555-0100"),
        covered(new AllowListPiiExtractor(delegate(), list)));
  }

  @Test
  void testAnyOfSeveralListsAllows() {
    final PiiExtractor extractor = new AllowListPiiExtractor(delegate(),
        PiiAllowList.of("555-0100"), PiiAllowList.of().withGlob("bob@*"));

    Assertions.assertEquals(List.of("jane@example.com"), covered(extractor));
  }

  @Test
  void testListsAreImmutable() {
    final PiiAllowList empty = PiiAllowList.of();
    final PiiAllowList withTerm = empty.withTerms(List.of("555-0100"));

    Assertions.assertEquals(3, new AllowListPiiExtractor(delegate(), empty).extract(TEXT).size());
    Assertions.assertEquals(2, new AllowListPiiExtractor(delegate(), withTerm)
        .extract(TEXT).size());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "ddd-dddd|555-0100|true",
      "ddd-dddd|555-01000|false",
      "ddd-dddd|55a-0100|false",
      "aa-w?|AB-9x|true",
      "aa-w?|AB-9|false",
      "\\d\\a|da|true",
      "\\d\\a|1a|false",
      "*|''|true",
      "a*a|abca|true",
      "a*a|abc1|false",
      "*@*.org|bob@corp.org|true",
      "?|😀|true",
      "a|é|true",
      "d|٣|true",
  })
  void testShapePatterns(String shape, String value, boolean matches) {
    Assertions.assertEquals(matches, PiiAllowList.of().withShape(shape)
        .allows(new PiiMention(new Span(0, value.length()), PiiMention.TYPE_PHONE, "x"), value));
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "*@example.com|jane@example.com|true",
      "*@example.com|jane@example.org|false",
      "d*|d1|true",
      "d*|11|false",
      "a?c|abc|true",
      "a?c|a😀c|true",
      "a\\*c|a*c|true",
      "a\\*c|abc|false",
      "*a*b*|xxaxxbxx|true",
      "*a*b*|xxbxxaxx|false",
  })
  void testGlobPatterns(String glob, String value, boolean matches) {
    Assertions.assertEquals(matches, PiiAllowList.of().withGlob(glob)
        .allows(new PiiMention(new Span(0, value.length()), PiiMention.TYPE_EMAIL, "x"), value));
  }

  @Test
  void testIgnoringCaseAppliesToPatterns() {
    final PiiAllowList list = PiiAllowList.of().withGlob("*@EXAMPLE.COM").ignoringCase();

    Assertions.assertEquals(List.of("555-0100", "bob@corp.org"),
        covered(new AllowListPiiExtractor(delegate(), list)));
  }

  @Test
  void testUppercaseShapeLettersStayLiteralWhenIgnoringCase() {
    final PiiAllowList list = PiiAllowList.of().withShape("ID-ddd").ignoringCase();
    final PiiMention mention = new PiiMention(new Span(0, 6), PiiMention.TYPE_PHONE, "x");

    Assertions.assertTrue(list.allows(mention, "id-123"));
    Assertions.assertFalse(list.allows(mention, "1d-123"));
  }

  /** Checks that a repeated type in the scope counts once instead of failing. */
  @Test
  void testRepeatedScopeTypesCountOnce() {
    final PiiAllowList list = PiiAllowList.of().withGlob("*")
        .forTypes(PiiMention.TYPE_EMAIL, PiiMention.TYPE_EMAIL);

    Assertions.assertEquals(List.of("555-0100"),
        covered(new AllowListPiiExtractor(delegate(), list)));
  }

  /**
   * Checks that a delegate result is validated as {@link CompositePiiExtractor} and
   * {@link PiiAnnotator} validate it, with an {@link IllegalArgumentException}.
   */
  @Test
  void testRejectsInvalidDelegateResults() {
    final PiiAllowList list = PiiAllowList.of("x");
    final List<PiiExtractor> invalid = List.of(
        text -> null,
        text -> java.util.Arrays.asList((PiiMention) null),
        new Fixed(List.of(new PiiMention(new Span(0, TEXT.length() + 1),
            PiiMention.TYPE_EMAIL, "x"))));
    for (final PiiExtractor delegate : invalid) {
      final PiiExtractor extractor = new AllowListPiiExtractor(delegate, list);
      Assertions.assertThrows(IllegalArgumentException.class, () -> extractor.extract(TEXT));
    }
  }

  @Test
  void testRejectsInvalidArguments() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiAllowList.of((String) null));
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiAllowList.of(""));
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiAllowList.of().withGlob(""));
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiAllowList.of().withShape("d\\"));
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiAllowList.of().forTypes());
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> PiiAllowList.of().withTerms(null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new AllowListPiiExtractor(null, PiiAllowList.of()));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new AllowListPiiExtractor(delegate()));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new AllowListPiiExtractor(delegate(), (PiiAllowList) null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> PiiAllowList.of().allows(null, TEXT));
  }
}
