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

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import opennlp.tools.langdetect.DefaultLanguageDetectorContextGenerator;
import opennlp.tools.langdetect.LanguageDetectorContextGenerator;
import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.ShrinkCharSequenceNormalizer;
import opennlp.tools.util.normalizer.TextNormalizer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the listings of the manual chapter {@code url-normalizer.xml}. The body of each method
 * is the listing of the section the method is named after, copied verbatim, so a change
 * here belongs in the chapter too.
 */
public class UrlNormalizerManualExampleTest {

  /** The listing of the section "Removing whole URLs". */
  @Test
  void testRemovingWholeUrls() {
    CharSequenceNormalizer normalizer =
        BoundedUrlCharSequenceNormalizer.getInstance();

    CharSequence text = normalizer.normalize(
        "See https://example.org:8080/a%20b, or mail me@example.org today.");

    assertEquals("See  , or mail   today.", text.toString());
  }

  /** The listing of the section "Where a URL starts and ends". */
  @Test
  void testWhereAUrlStartsAndEnds() {
    BoundedUrlCharSequenceNormalizer normalizer =
        BoundedUrlCharSequenceNormalizer.getInstance();

    assertEquals("Open  , then  !", normalizer.normalize(
        "Open http://example.com/a, then https://example.com/b!").toString());
    assertEquals("(see  ).", normalizer.normalize(
        "(see http://en.wikipedia.org/wiki/Foo_(bar)).").toString());
    assertEquals("„ “", normalizer.normalize("„http://[::1]:8080/x“").toString());
    assertEquals("git+https://user@github.com/x", normalizer.normalize(
        "git+https://user@github.com/x").toString());
    assertEquals("blob:https://user: /", normalizer.normalize(
        "blob:https://user:pass@example.com/").toString());
  }

  /** The listing of the section "Email addresses". */
  @Test
  void testEmailAddresses() {
    BoundedUrlCharSequenceNormalizer normalizer =
        BoundedUrlCharSequenceNormalizer.getInstance();

    assertEquals("mailto: ",
        normalizer.normalize("mailto:me@example.com").toString());
    assertEquals("write to  ",
        normalizer.normalize("write to me@example.com.").toString());
    assertEquals("a@b", normalizer.normalize("a@b").toString());
    assertEquals(List.of(new Span(0, 31, "url")),
        normalizer.find("https://user:pass@example.com/x"));
  }

  /** The listing of the section "Finding and mapping the replacements". */
  @Test
  void testFindingAndMappingTheReplacements() {
    BoundedUrlCharSequenceNormalizer normalizer =
        BoundedUrlCharSequenceNormalizer.getInstance();
    String text = "See https://example.org/a, mail me@example.org today.";

    List<String> found = new ArrayList<>();
    for (Span span : normalizer.find(text)) {
      found.add(span.getType() + " " + span.getCoveredText(text));
    }
    AlignedText aligned = normalizer.normalizeAligned(text);

    assertEquals(
        List.of("url https://example.org/a", "email me@example.org"), found);
    assertEquals("See  , mail   today.", aligned.normalizedString());
    assertEquals(new Span(4, 25), aligned.toOriginalSpan(4, 5));
  }

  /** The listing of the section "Running in an aligned pipeline". */
  @Test
  void testRunningInAnAlignedPipeline() {
    OffsetAwareNormalizer pipeline = TextNormalizer.builder()
        .with(BoundedUrlCharSequenceNormalizer.getInstance())
        .fullCaseFold()
        .buildAligned();

    AlignedText aligned =
        pipeline.normalizeAligned("Visit HTTP://Example.ORG/X Now");

    assertEquals("visit   now", aligned.normalizedString());
    assertEquals(new Span(6, 26), aligned.toOriginalSpan(6, 7));
  }

  /** The listing of the section "Internationalized email addresses". */
  @Test
  void testInternationalizedEmailAddresses() {
    BoundedUrlCharSequenceNormalizer ascii =
        BoundedUrlCharSequenceNormalizer.getInstance();
    BoundedUrlCharSequenceNormalizer normalizer =
        ascii.withInternationalizedAddresses();

    assertEquals("write to   or  ", normalizer.normalize(
        "write to José@example.com or 用户@例子.广告").toString());
    assertEquals("mail   now",
        normalizer.normalize("mail user@example。com now").toString());
    assertEquals(" 。", normalizer.normalize("用户@例子。广告。").toString());
    assertEquals("write to José@example.com",
        ascii.normalize("write to José@example.com").toString());
  }

  /** The listing of the section "Using it for language detection". */
  @Test
  void testUsingItForLanguageDetection() {
    LanguageDetectorContextGenerator generator =
        new DefaultLanguageDetectorContextGenerator(1, 3,
            BoundedUrlCharSequenceNormalizer.getInstance()
                .withInternationalizedAddresses(),
            ShrinkCharSequenceNormalizer.getInstance());

    CharSequence[] context =
        generator.getContext("write to José@example.com today");

    assertArrayEquals(generator.getContext("write to today"), context);
  }
}
