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

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.document.Annotation;
import opennlp.tools.util.Span;

/** Tests rewritten text and mapping of every source span in short documents. */
class PiiRewriteTest {

  private static final String TYPE = "id";
  private static final String ANNOTATION_TYPE = "token";
  private static final double PROBABILITY = 0.75;
  private static final HmacTokenizer TOKENIZER = new HmacTokenizer(
      "0123456789abcdef0123456789abcdef".getBytes(StandardCharsets.UTF_8));

  private enum Mode {
    NUMBERED, BRACKETED, HMAC
  }

  /**
   * Enumerates zero, one and two non-overlapping replacements for each source text. A
   * span that cuts a supplementary character is replaced with the complete character, so
   * 2 spans are only paired when they stay apart after that extension.
   *
   * @return The text, ordered replacement spans and rewriting method.
   */
  private static Stream<Arguments> replacements() {
    final List<Arguments> cases = new ArrayList<>();
    for (final String text : List.of("", "abcdefgh", "\uD83D\uDE00abc\uD835\uDD52")) {
      final List<List<Span>> plans = new ArrayList<>();
      plans.add(List.of());
      for (int start = 0; start < text.length(); start++) {
        for (int end = start + 1; end <= text.length(); end++) {
          final Span first = new Span(start, end);
          plans.add(List.of(first));
          for (int nextStart = end; nextStart < text.length(); nextStart++) {
            for (int nextEnd = nextStart + 1; nextEnd <= text.length(); nextEnd++) {
              final Span next = new Span(nextStart, nextEnd);
              if (replaced(text, first).getEnd() <= replaced(text, next).getStart()) {
                plans.add(List.of(first, next));
              }
            }
          }
        }
      }
      for (final List<Span> plan : plans) {
        for (final Mode mode : Mode.values()) {
          cases.add(Arguments.of(text, plan, mode));
        }
      }
    }
    return cases.stream();
  }

  /**
   * Extends a span that cuts a supplementary character to the complete character, as
   * {@link PiiRewrite} replaces it.
   *
   * @param text The text.
   * @param span The mention span.
   * @return The replaced range.
   */
  private static Span replaced(String text, Span span) {
    return new Span(cutsCharacter(text, span.getStart()) ? span.getStart() - 1 : span.getStart(),
        cutsCharacter(text, span.getEnd()) ? span.getEnd() + 1 : span.getEnd());
  }

  /**
   * Tests whether an offset lies between the surrogates of a supplementary character.
   *
   * @param text The text.
   * @param offset The offset.
   * @return {@code true} if the offset cuts a character.
   */
  private static boolean cutsCharacter(String text, int offset) {
    return offset > 0 && offset < text.length() && Character.isLowSurrogate(text.charAt(offset));
  }

  /**
   * Checks all source offsets and spans, including empty spans inside replacements.
   *
   * @param text The original text.
   * @param mentionSpans The mention spans; one that cuts a supplementary character is
   *                     replaced with the complete character.
   * @param mode The rewriting method.
   */
  @ParameterizedTest
  @MethodSource("replacements")
  void testEverySourceSpan(String text, List<Span> mentionSpans, Mode mode) {
    final List<PiiMention> mentions = mentionSpans.stream()
        .map(span -> new PiiMention(span, TYPE, "value" + span.getStart())).toList();
    final List<Span> spans = mentionSpans.stream().map(span -> replaced(text, span)).toList();
    final PiiRewrite rewrite = rewrite(text, mentions, mode);
    final PiiRewrite reversed = rewrite(text, mentions.reversed(), mode);
    Assertions.assertEquals(rewrite.text(), reversed.text());
    Assertions.assertEquals(rewrite.mentions(), reversed.mentions());
    final List<Span> labels = rewrite.mentions().stream().map(PiiMention::span).toList();
    assertText(text, spans, rewrite);

    for (int start = 0; start <= text.length(); start++) {
      final int mappedStart = boundary(start, false, spans, labels);
      Assertions.assertEquals(mappedStart, rewrite.mapOffset(start));
      for (int end = start; end <= text.length(); end++) {
        final Span source = new Span(start, end, ANNOTATION_TYPE, PROBABILITY);
        final int mappedEnd = start == end ? mappedStart : boundary(end, true, spans, labels);
        final Span expected = new Span(mappedStart, mappedEnd, ANNOTATION_TYPE, PROBABILITY);
        final Span actual = rewrite.mapSpan(source);
        Assertions.assertEquals(expected, actual, () -> "source " + source);
        Assertions.assertEquals(!cutsInto(source, spans), rewrite.isExact(source),
            () -> "exactness of " + source);
        Assertions.assertEquals(PROBABILITY, actual.getProb());

        final Object value = new Object();
        final List<Annotation<Object>> mapped = rewrite.remap(List.of(new Annotation<>(source, value)));
        if (start == end) {
          Assertions.assertTrue(mapped.isEmpty(), () -> "empty source " + source);
        } else {
          Assertions.assertEquals(1, mapped.size());
          Assertions.assertEquals(expected, mapped.getFirst().span());
          Assertions.assertSame(value, mapped.getFirst().value());
        }
      }
    }
  }

  /**
   * Tests whether a span starts or ends strictly inside a replaced value.
   *
   * @param source The original span.
   * @param spans The replacement locations.
   * @return {@code true} if mapping {@code source} moves one of its offsets to a label edge.
   */
  private boolean cutsInto(Span source, List<Span> spans) {
    for (final Span replaced : spans) {
      if (inside(source.getStart(), replaced) || inside(source.getEnd(), replaced)) {
        return true;
      }
    }
    return false;
  }

  private boolean inside(int offset, Span replaced) {
    return replaced.getStart() < offset && offset < replaced.getEnd();
  }

  /**
   * Reconstructs expected text from source gaps and the returned replacement labels.
   *
   * @param text The source text.
   * @param spans The original replacement locations.
   * @param rewrite The result to check.
   */
  private void assertText(String text, List<Span> spans, PiiRewrite rewrite) {
    final StringBuilder expected = new StringBuilder();
    int copied = 0;
    for (int i = 0; i < spans.size(); i++) {
      expected.append(text, copied, spans.get(i).getStart());
      final PiiMention label = rewrite.mentions().get(i);
      Assertions.assertEquals(expected.length(), label.span().getStart());
      expected.append(label.normalized());
      Assertions.assertEquals(expected.length(), label.span().getEnd());
      Assertions.assertEquals(TYPE, label.type());
      copied = spans.get(i).getEnd();
    }
    expected.append(text, copied, text.length());
    Assertions.assertEquals(expected.toString(), rewrite.text());
  }

  /**
   * Maps a boundary by scanning original and rewritten replacement intervals.
   *
   * @param offset The source boundary.
   * @param end Whether an interior boundary maps to the replacement end.
   * @param sources Original replacement spans.
   * @param labels Rewritten replacement spans.
   * @return The rewritten boundary.
   */
  private int boundary(int offset, boolean end, List<Span> sources, List<Span> labels) {
    int shift = 0;
    for (int i = 0; i < sources.size(); i++) {
      final Span source = sources.get(i);
      final Span label = labels.get(i);
      if (offset <= source.getStart()) {
        return offset + shift;
      }
      if (offset < source.getEnd()) {
        return end ? label.getEnd() : label.getStart();
      }
      shift += label.length() - source.length();
    }
    return offset + shift;
  }

  /**
   * Selects a rewriter with shortening, expanding or keyed labels.
   *
   * @param text The source text.
   * @param mentions The mentions to replace.
   * @param mode The rewriting method.
   * @return The rewritten text and offset mapping.
   */
  private PiiRewrite rewrite(CharSequence text, List<PiiMention> mentions, Mode mode) {
    return switch (mode) {
      case NUMBERED -> new Pseudonymizer().rewrite(text, mentions);
      case BRACKETED -> new Pseudonymizer("[", "]").rewrite(text, mentions);
      case HMAC -> TOKENIZER.rewrite(text, mentions);
    };
  }

  /**
   * Rejects offsets outside the original source, including integer limits.
   *
   * @param offset The invalid offset.
   */
  @ParameterizedTest
  @ValueSource(ints = {-1, 9, Integer.MIN_VALUE, Integer.MAX_VALUE})
  void testRejectsInvalidOffsets(int offset) {
    final PiiRewrite rewrite = rewrite("abcdefgh", List.of(
        new PiiMention(new Span(2, 6), TYPE, "value")), Mode.NUMBERED);
    Assertions.assertThrows(IndexOutOfBoundsException.class, () -> rewrite.mapOffset(offset));
    if (offset >= 0) {
      Assertions.assertThrows(IndexOutOfBoundsException.class,
          () -> rewrite.mapSpan(new Span(offset, offset)));
      Assertions.assertThrows(IndexOutOfBoundsException.class,
          () -> rewrite.mapSpan(new Span(0, offset)));
    }
  }

  /** Checks ownership of the source text and mention list after rewriting. */
  @Test
  void testResultDoesNotRetainMutableInputs() {
    final StringBuilder source = new StringBuilder("abcdefgh");
    final List<PiiMention> mentions = new ArrayList<>();
    mentions.add(new PiiMention(new Span(2, 6), TYPE, "value"));
    final PiiRewrite rewrite = rewrite(source, mentions, Mode.NUMBERED);
    source.setLength(0);
    mentions.clear();

    Assertions.assertEquals("abID-1gh", rewrite.text());
    Assertions.assertEquals(8, rewrite.mapOffset(8));
    Assertions.assertEquals(new Span(2, 6), rewrite.mentions().getFirst().span());
    Assertions.assertThrows(UnsupportedOperationException.class, () -> rewrite.mentions().clear());
  }

  /** Checks that a span cutting into a replaced value is reported as widened. */
  @Test
  void testReportsSpansThatCutIntoAReplacement() {
    final PiiRewrite rewrite = rewrite("call 555-0100 now", List.of(
        new PiiMention(new Span(5, 13), TYPE, "555-0100")), Mode.NUMBERED);

    Assertions.assertTrue(rewrite.isExact(new Span(0, 4)));
    Assertions.assertTrue(rewrite.isExact(new Span(5, 13)));
    Assertions.assertTrue(rewrite.isExact(new Span(0, 17)));
    Assertions.assertFalse(rewrite.isExact(new Span(9, 17)));
    Assertions.assertFalse(rewrite.isExact(new Span(0, 9)));
    Assertions.assertFalse(rewrite.isExact(new Span(7, 7)));
    Assertions.assertThrows(IllegalArgumentException.class, () -> rewrite.isExact(null));
    Assertions.assertThrows(IndexOutOfBoundsException.class, () -> rewrite.isExact(new Span(0, 18)));
  }

  /**
   * Checks that an empty mention at the start of a longer mention inserts its label before
   * the longer replacement, in either input order and for each rewriting method.
   *
   * @param mode The rewriting method.
   */
  @ParameterizedTest
  @EnumSource(Mode.class)
  void testEmptyMentionAtTheStartOfALongerMention(Mode mode) {
    final PiiMention empty = new PiiMention(new Span(2, 2), "marker", "m");
    final PiiMention longer = new PiiMention(new Span(2, 5), TYPE, "cde");
    final PiiRewrite rewrite = rewrite("abcdefg", List.of(longer, empty), mode);
    final PiiRewrite reversed = rewrite("abcdefg", List.of(empty, longer), mode);

    Assertions.assertEquals(rewrite.text(), reversed.text());
    final List<PiiMention> labels = rewrite.mentions();
    Assertions.assertEquals(List.of("marker", TYPE), labels.stream().map(PiiMention::type).toList());
    final String first = labels.get(0).normalized();
    final String second = labels.get(1).normalized();
    Assertions.assertEquals("ab" + first + second + "fg", rewrite.text());
    Assertions.assertEquals(new Span(2, 2 + first.length()), labels.get(0).span());
    Assertions.assertEquals(2, rewrite.mapOffset(2));
    Assertions.assertEquals(2 + first.length(), rewrite.mapOffset(3));
    Assertions.assertEquals(2 + first.length() + second.length(), rewrite.mapOffset(5));
  }

  /**
   * Checks that a mention starting or ending between the surrogates of a supplementary
   * character replaces the complete character, so the output keeps no unpaired surrogate.
   * An empty mention inside a character is inserted before it.
   *
   * @param start The mention start in {@code x\uD83D\uDE00y\uD835\uDD52z}.
   * @param end The mention end.
   * @param expected The rewritten text.
   */
  @ParameterizedTest
  @CsvSource({
      "1, 2, xID-1y\uD835\uDD52z",
      "2, 3, xID-1y\uD835\uDD52z",
      "2, 4, xID-1\uD835\uDD52z",
      "0, 2, ID-1y\uD835\uDD52z",
      "4, 5, x\uD83D\uDE00yID-1z",
      "2, 5, xID-1z",
      "2, 2, xID-1\uD83D\uDE00y\uD835\uDD52z",
      "5, 5, x\uD83D\uDE00yID-1\uD835\uDD52z",
  })
  void testMentionCuttingASurrogatePairReplacesTheCharacter(int start, int end,
      String expected) {
    final PiiRewrite rewrite = rewrite("x\uD83D\uDE00y\uD835\uDD52z",
        List.of(new PiiMention(new Span(start, end), TYPE, "value")), Mode.NUMBERED);

    Assertions.assertEquals(expected, rewrite.text());
    final Span label = rewrite.mentions().getFirst().span();
    Assertions.assertEquals("ID-1", rewrite.text().substring(label.getStart(), label.getEnd()));
  }

  /**
   * Checks offset mapping and exactness for a replacement extended to a complete
   * supplementary character, and that mentions cutting the same character from either
   * side are replaced once.
   */
  @Test
  void testExtendedReplacementMapsOffsets() {
    final PiiRewrite rewrite = rewrite("x\uD83D\uDE00y", List.of(
        new PiiMention(new Span(1, 2), TYPE, "high"),
        new PiiMention(new Span(2, 3), TYPE, "low")), Mode.NUMBERED);

    Assertions.assertEquals("xID-1y", rewrite.text());
    Assertions.assertEquals(1, rewrite.mentions().size());
    Assertions.assertEquals(1, rewrite.mapOffset(1));
    Assertions.assertEquals(1, rewrite.mapOffset(2));
    Assertions.assertEquals(5, rewrite.mapOffset(3));
    Assertions.assertEquals(new Span(1, 5), rewrite.mapSpan(new Span(1, 2)));
    Assertions.assertTrue(rewrite.isExact(new Span(1, 3)));
    Assertions.assertFalse(rewrite.isExact(new Span(0, 2)));
  }

  /**
   * Checks that resolving many mentions stays close to linear: a million mentions and a
   * longer mention over the first of them complete well inside the timeout.
   */
  @Test
  @Timeout(value = 60, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
  void testManyMentionsComplete() {
    final int count = 1_000_000;
    final String text = "a-".repeat(count);
    final List<PiiMention> mentions = new ArrayList<>(count + 1);
    for (int i = 0; i < count; i++) {
      mentions.add(new PiiMention(new Span(2 * i, 2 * i + 1), TYPE, "a"));
    }
    mentions.add(new PiiMention(new Span(0, 3), TYPE, "a-a"));

    final PiiRewrite rewrite = new Pseudonymizer().rewrite(text, mentions);

    Assertions.assertEquals(count - 1, rewrite.mentions().size());
    Assertions.assertTrue(rewrite.text().startsWith("ID-1-ID-2-"));
  }

  /** Checks the positional-only annotation contract of remap. */
  @Test
  void testRejectsAnnotationsWithoutSpans() {
    final PiiRewrite rewrite = rewrite("abcdefgh", List.of(), Mode.NUMBERED);
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> rewrite.remap(List.of(Annotation.of("category"))));
  }
}
