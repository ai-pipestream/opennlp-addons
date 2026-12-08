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

package opennlp.tools.normalizer.url;

import java.util.List;
import java.util.SplittableRandom;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;

/**
 * Checks on random texts that {@code find}, {@code normalize} and {@code normalizeAligned}
 * describe the same replacements, for both shared instances.
 */
class ScanInvariantsTest {

  private static final BoundedUrlCharSequenceNormalizer ASCII =
      BoundedUrlCharSequenceNormalizer.getInstance();

  private static final BoundedUrlCharSequenceNormalizer INTERNATIONALIZED =
      ASCII.withInternationalizedAddresses();

  private static final String[] ASCII_PIECES = {"a", "b", "Z", "1", " ", ".", ",", "-", "+", "_",
      "@", ":", "/", "%", ";", "?", "'", "\"", "<", "(", ")", "[", "]", "}", "http", "https",
      "HTTP", "://", "http://", "x.com", "co", "a@b", "@b.co", "git+", "blob:", "\t"};

  private static final String[] PIECES = {"a", "b", " ", ".", "-", "_", "@", ":", "/", "(", ")",
      "]", "'", "http://", "https://", "x.com", "a@b", "@b.co", "\u00E9", "\u0301",
      "\uD83D\uDE00", "\uD835\uDC00", "\uD800", "\uDC00", "\u7528", "\u4F8B", "\u3002", "\uFF0E",
      "\uFF61", "\u3001", "\u201C", "\u2019", "\u00A0", "\u200B"};

  private static String randomText(SplittableRandom random, String[] pieces) {
    final StringBuilder text = new StringBuilder();
    final int count = random.nextInt(20);
    for (int k = 0; k < count; k++) {
      text.append(pieces[random.nextInt(pieces.length)]);
    }
    return text.toString();
  }

  private static boolean splitsASurrogatePair(String text, int index) {
    return index > 0 && index < text.length() && Character.isHighSurrogate(text.charAt(index - 1))
        && Character.isLowSurrogate(text.charAt(index));
  }

  /**
   * Checks the spans of one text and rebuilds the output from them.
   *
   * @param normalizer The normalizer to check.
   * @param text The text.
   */
  private static void checkSpans(BoundedUrlCharSequenceNormalizer normalizer, String text) {
    final List<Span> spans = normalizer.find(text);
    final StringBuilder expected = new StringBuilder();
    int cursor = 0;
    for (Span span : spans) {
      Assertions.assertTrue(span.getStart() >= cursor && span.getEnd() > span.getStart(),
          () -> "Spans out of order or empty in \"" + text + "\": " + spans);
      Assertions.assertFalse(splitsASurrogatePair(text, span.getStart())
          || splitsASurrogatePair(text, span.getEnd()), () -> span + " splits a pair in " + text);
      final String covered = span.getCoveredText(text).toString();
      if (BoundedUrlCharSequenceNormalizer.TYPE_URL.equals(span.getType())) {
        Assertions.assertTrue(covered.regionMatches(true, 0, "http", 0, 4), covered);
      } else {
        Assertions.assertEquals(BoundedUrlCharSequenceNormalizer.TYPE_EMAIL, span.getType());
        Assertions.assertTrue(covered.indexOf('@') > 0, covered);
      }
      expected.append(text, cursor, span.getStart()).append(' ');
      cursor = span.getEnd();
    }
    expected.append(text, cursor, text.length());

    Assertions.assertEquals(expected.toString(), normalizer.normalize(text).toString());
    final AlignedText aligned = normalizer.normalizeAligned(text);
    Assertions.assertEquals(expected.toString(), aligned.normalizedString());
    int offset = 0;
    cursor = 0;
    for (Span span : spans) {
      offset += span.getStart() - cursor;
      Assertions.assertEquals(new Span(span.getStart(), span.getEnd()),
          aligned.toOriginalSpan(offset, offset + 1));
      offset++;
      cursor = span.getEnd();
    }
  }

  @Test
  void testSpansOutputAndAlignmentAgree() {
    final SplittableRandom random = new SplittableRandom(7);
    for (int n = 0; n < 20_000; n++) {
      final String text = randomText(random, n % 2 == 0 ? PIECES : ASCII_PIECES);
      checkSpans(ASCII, text);
      checkSpans(INTERNATIONALIZED, text);
    }
  }

  @Test
  void testBothScansAgreeOnAsciiText() {
    final SplittableRandom random = new SplittableRandom(11);
    for (int n = 0; n < 20_000; n++) {
      final String text = randomText(random, ASCII_PIECES);
      Assertions.assertEquals(ASCII.find(text), INTERNATIONALIZED.find(text), text);
    }
  }
}
