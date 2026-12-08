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

import java.nio.CharBuffer;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.TextNormalizer;

/** Tests reporting what was replaced and mapping the output back to the input. */
class BoundedUrlSpansTest {

  private static final BoundedUrlCharSequenceNormalizer NORMALIZER =
      BoundedUrlCharSequenceNormalizer.getInstance();

  @Test
  void testFindReportsTypedSpans() {
    final String text = "See https://example.org/a, mail me@example.org or ftp://x.org/f.";

    final List<Span> found = NORMALIZER.find(text);

    Assertions.assertEquals(List.of(
        new Span(4, 25, BoundedUrlCharSequenceNormalizer.TYPE_URL),
        new Span(32, 46, BoundedUrlCharSequenceNormalizer.TYPE_EMAIL)), found);
    Assertions.assertEquals("https://example.org/a", found.get(0).getCoveredText(text));
    Assertions.assertEquals("url", found.get(0).getType());
    Assertions.assertEquals("email", found.get(1).getType());
    Assertions.assertThrows(UnsupportedOperationException.class, () -> found.add(new Span(0, 1)));
  }

  @Test
  void testFindSkipsAddressesInsideUrls() {
    Assertions.assertEquals(List.of(new Span(0, 32, BoundedUrlCharSequenceNormalizer.TYPE_URL)),
        NORMALIZER.find("http://user:pass@example.com/x/y"));
    Assertions.assertEquals(List.of(),
        NORMALIZER.find("redis://user:pass@host.example/0"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"", "plain text", "http://", "a@b", "git+https://x.org/"})
  void testFindReportsNothingWithoutAMatch(String text) {
    final List<Span> found = NORMALIZER.find(text);

    Assertions.assertEquals(List.of(), found);
    Assertions.assertThrows(UnsupportedOperationException.class, () -> found.add(new Span(0, 1)));
  }

  @Test
  void testSpansAreUtf16OffsetsOfTheText() {
    final String text = "\uD83D\uDE00 http://x.y/\uD83D\uDE00 a@bc \uD835\uDC00";

    final List<Span> found = NORMALIZER.find(text);

    Assertions.assertEquals(List.of(new Span(3, 16, BoundedUrlCharSequenceNormalizer.TYPE_URL),
        new Span(17, 21, BoundedUrlCharSequenceNormalizer.TYPE_EMAIL)), found);
    Assertions.assertEquals("http://x.y/\uD83D\uDE00", found.get(0).getCoveredText(text));
  }

  @Test
  void testFindAcceptsAnyCharSequence() {
    final String text = "a http://example.com/x b@cd";
    final List<Span> expected = NORMALIZER.find(text);

    Assertions.assertEquals(expected, NORMALIZER.find(new StringBuilder(text)));
    Assertions.assertEquals(expected, NORMALIZER.find(CharBuffer.wrap(text.toCharArray())));
  }

  @Test
  void testIsOffsetAware() {
    Assertions.assertInstanceOf(OffsetAwareNormalizer.class, NORMALIZER);
  }

  @Test
  void testEachReplacementMapsBackToWhatItReplaced() {
    final String text = "See https://example.org/a, mail me@example.org today.";

    final AlignedText aligned = NORMALIZER.normalizeAligned(text);

    Assertions.assertEquals("See  , mail   today.", aligned.normalizedString());
    Assertions.assertEquals(new Span(4, 25), aligned.toOriginalSpan(4, 5));
    Assertions.assertEquals(new Span(32, 46), aligned.toOriginalSpan(12, 13));
    Assertions.assertEquals(new Span(47, 52), aligned.toOriginalSpan(14, 19));
    Assertions.assertEquals(new Span(14, 19), aligned.toNormalizedSpan(47, 52));
  }

  @ParameterizedTest
  @ValueSource(strings = {"", "plain text", "http://a.b/", "x http://a.b/ y me@c.de z",
      "\uD83D\uDE00 https://example.com/\uD83D\uDE00 \uD800", "telnet://u:p@host/ a@bc"})
  void testAlignedOutputEqualsNormalize(String text) {
    Assertions.assertEquals(NORMALIZER.normalize(text).toString(),
        NORMALIZER.normalizeAligned(text).normalizedString());
  }

  @Test
  void testKeptTextMapsOneToOne() {
    final String text = "\uD83D\uDE00 http://x.y/ \u00E9";

    final AlignedText aligned = NORMALIZER.normalizeAligned(text);

    Assertions.assertEquals("\uD83D\uDE00   \u00E9", aligned.normalizedString());
    Assertions.assertEquals(new Span(0, 2), aligned.toOriginalSpan(0, 2));
    Assertions.assertEquals(new Span(3, 14), aligned.toOriginalSpan(3, 4));
    Assertions.assertEquals(new Span(15, 16), aligned.toOriginalSpan(5, 6));
    Assertions.assertEquals(new Span(3, 4), aligned.toNormalizedSpan(3, 14));
    Assertions.assertEquals(new Span(3, 4), aligned.toNormalizedSpan(5, 9));
  }

  @Test
  void testAlignedTextKeepsTheOriginal() {
    final String text = "mail me@example.org";

    final AlignedText aligned = NORMALIZER.normalizeAligned(text);

    Assertions.assertSame(text, aligned.original());
    Assertions.assertEquals(text.length(), aligned.alignment().originalLength());
    Assertions.assertEquals(6, aligned.alignment().normalizedLength());
  }

  @Test
  void testRunsInAnAlignedPipeline() {
    final OffsetAwareNormalizer pipeline = TextNormalizer.builder()
        .with(NORMALIZER)
        .fullCaseFold()
        .buildAligned();

    final AlignedText aligned = pipeline.normalizeAligned("Visit HTTP://Example.ORG/X Now");

    Assertions.assertEquals("visit   now", aligned.normalizedString());
    Assertions.assertEquals(new Span(6, 26), aligned.toOriginalSpan(6, 7));
  }

  @Test
  void testRejectsNull() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> NORMALIZER.find(null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> NORMALIZER.normalizeAligned(null));
  }
}
