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

import java.util.SplittableRandom;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.normalizer.UrlCharSequenceNormalizer;

/**
 * Checks that the default instance produces the output of core's
 * {@link UrlCharSequenceNormalizer} in its default mode, as the manual states.
 */
class CoreParityTest {

  private static final UrlCharSequenceNormalizer CORE = UrlCharSequenceNormalizer.getInstance();

  private static final BoundedUrlCharSequenceNormalizer BOUNDED =
      BoundedUrlCharSequenceNormalizer.getInstance();

  /** The pieces random texts are made of: URL and address parts, delimiters, and non-ASCII. */
  private static final String[] PIECES = {"a", "b", "Z", "1", " ", ".", ",", "-", "+", "_", "@",
      ":", "/", "%", "~", ";", "=", "&", "?", "#", "!", "'", "\"", "<", ">", "(", ")", "[", "]",
      "{", "}", "http", "https", "HTTP", "ttp", "://", "http://", "https://", "s", "x.com", "co",
      ".com", "a@b", "@b.co", "git+", "blob:", "\u00E9", "\u0301", "\uD83D\uDE00", "\uD800",
      "\uDC00", "\u7528", "\u3002", "\uFF0E", "\u201C", "\u201D", "\u2019", "\u00A0", "\t", "\n",
      "\u200B", "\u3000"};

  @ParameterizedTest
  @ValueSource(strings = {
      "", "plain text", "See https://example.org:8080/a%20b, or mail me@example.org today.",
      "http://user:pass@foo.example.com:8080/x?y#z", "http://[::1]/", "HTTP://EXAMPLE.COM/",
      "http://m\u00FCnchen.de/stra\u00DFe", "(http://example.com/a).", "http://example.com/a(b))",
      "http://example.com/a'", "\u201Chttp://example.com/a\u201D", "git+https://github.com/x",
      "blob:https://example.com/", "see:http://example.com/a", "telnet://user:pass@foobar.com:23/",
      "http://example.com/a\u00A0b", "http://example.com/a\u2028b", "http://example.com/a\u200Bb",
      "http://", "http://.", "http:/x", "asd.fdfa@hasdk23.com.br 2nnfdf", "a@b", "a@bc",
      "\u00E9a@b.co", "Jos\u00E9@example.com", "x http://a.b/ y https://c.d/e z",
      "http://a.b/?q=http://c.d/", "\uD83D\uDE00 https://example.com/\uD83D\uDE00 \uD800 a@bc",
      "blob:https://user:pass@example.com/", "view-source:http://user@example.com/",
      "e\u0301http://example.com/", "\uD835\uDC00http://example.com/", "http://example.com/x)(a)",
      "write to me@example.com.", "x@y-.", ".user@x.com", "a@bchttp://x.y/",
      "https://example.com,me@example.org", "mailto:me@example.com", "http://example.com\\path",
      "http:///triple-slash", "https://.leading.dot", "user@example.com:25", "a@b@cd.com",
      "\u8BBF\u95EEhttp://example.com", "https://example.com/a\u3002\u4E0B", "user@example\u3002com",
      "http://[2001:db8::1]/x)", "[http://[::1]]", "http://example.com/a\u201Ab"})
  void testDefaultOutputMatchesCore(String text) {
    Assertions.assertEquals(CORE.normalize(text).toString(), BOUNDED.normalize(text).toString());
  }

  @Test
  void testRandomTextsMatchCore() {
    final SplittableRandom random = new SplittableRandom(42);
    for (int n = 0; n < 50_000; n++) {
      final StringBuilder text = new StringBuilder();
      final int pieces = random.nextInt(24);
      for (int k = 0; k < pieces; k++) {
        text.append(PIECES[random.nextInt(PIECES.length)]);
      }
      final String expected = CORE.normalize(text).toString();
      final String actual = BOUNDED.normalize(text).toString();
      if (!expected.equals(actual)) {
        Assertions.assertEquals(expected, actual, "On \"" + text + "\"");
      }
    }
  }

  /** Every code point, unpaired surrogates included, inside a body, before a scheme and in an address. */
  @Test
  void testEveryCodePointMatchesCore() {
    for (int codePoint = 0; codePoint <= Character.MAX_CODE_POINT; codePoint++) {
      final String c = new String(Character.toChars(codePoint));
      for (String text : new String[] {"http://a.b/c" + c + "d", c + "http://a.b/c",
          "a" + c + "b@cd.e", "a@b" + c + "c.d"}) {
        final String expected = CORE.normalize(text).toString();
        final String actual = BOUNDED.normalize(text).toString();
        if (!expected.equals(actual)) {
          Assertions.assertEquals(expected, actual, "On U+" + Integer.toHexString(codePoint));
        }
      }
    }
  }
}
