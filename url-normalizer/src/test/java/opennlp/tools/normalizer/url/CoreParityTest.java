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

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.normalizer.UrlCharSequenceNormalizer;

/**
 * Checks that the default instance produces the output of core's
 * {@link UrlCharSequenceNormalizer} in its default mode, as the manual states.
 */
class CoreParityTest {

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
      "http://a.b/?q=http://c.d/", "\uD83D\uDE00 https://example.com/\uD83D\uDE00 \uD800 a@bc"})
  void testDefaultOutputMatchesCore(String text) {
    Assertions.assertEquals(UrlCharSequenceNormalizer.getInstance().normalize(text).toString(),
        BoundedUrlCharSequenceNormalizer.getInstance().normalize(text).toString());
  }
}
