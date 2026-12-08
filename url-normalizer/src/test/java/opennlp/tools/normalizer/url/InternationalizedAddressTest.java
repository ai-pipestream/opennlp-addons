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

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.util.Span;

/** Tests matching email addresses with non-ASCII local parts and domains. */
class InternationalizedAddressTest {

  private static final BoundedUrlCharSequenceNormalizer ASCII =
      BoundedUrlCharSequenceNormalizer.getInstance();

  private static final BoundedUrlCharSequenceNormalizer INTERNATIONALIZED =
      ASCII.withInternationalizedAddresses();

  @Test
  void testManualExample() {
    BoundedUrlCharSequenceNormalizer normalizer =
        BoundedUrlCharSequenceNormalizer.getInstance().withInternationalizedAddresses();

    String text = normalizer.normalize(
        "write to Jos\u00E9@example.com or \u7528\u6237@\u4F8B\u5B50.\u5E7F\u544A").toString();

    Assertions.assertEquals("write to   or  ", text);
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "write to Jos\u00E9@example.com today|'write to   today'",
      "\u7528\u6237@\u4F8B\u5B50.\u5E7F\u544A now|'  now'",
      "\u00E9a@b.co|' '",
      "x\u00E9a@b.co|' '",
      "a\u0301@bc|' '",
      "an@\u00E9x|' '",
      "\u0639\u0631\u0628@\u0645\u062B\u0627\u0644.\u0634\u0628 ok|'  ok'",
      "\u03B1\u03B2@\u03B3\u03B4.\u03B5\u03BB|' '",
      "ok@\u0939\u093F\u0928\u094D\u0926\u0940.\u092D\u093E\u0930\u0924|' '",
  })
  void testReplacesInternationalizedAddresses(String text, String expected) {
    Assertions.assertEquals(expected, INTERNATIONALIZED.normalize(text).toString());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "write to Jos\u00E9@example.com today|'write to Jos\u00E9@example.com today'",
      "\u00E9a@b.co|'\u00E9 '",
      "a\u0301@bc|'a\u0301@bc'",
      "user@example\u3002com|' \u3002com'",
  })
  void testTheDefaultScanStaysAscii(String text, String expected) {
    Assertions.assertEquals(expected, ASCII.normalize(text).toString());
  }

  @Test
  void testAsciiAddressesAndUrlsAreUnchanged() {
    final String text = "mail me@example.org, see https://\u00FCber.example/\u00E4 or "
        + "redis://user:pass@host/0 now";

    Assertions.assertEquals(ASCII.normalize(text).toString(),
        INTERNATIONALIZED.normalize(text).toString());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "user@example\u3002com|' '",
      "user@example\uFF0Ecom|' '",
      "user@example\uFF61com|' '",
      "\u7528\u6237@\u4F8B\u5B50\u3002\u5E7F\u544A now|'  now'",
      "a@b\u3002\u3002cd|' '",
      "a@b\u3002.cd|' '",
      "user@example\u3002com\uFF61|' \uFF61'",
      "mail user@example.com\u3002|'mail  \u3002'",
      "\u7528\u6237@\u4F8B\u5B50\u3002\u3002|' \u3002\u3002'",
  })
  void testIdnFullStopsSeparateDomainLabels(String text, String expected) {
    Assertions.assertEquals(expected, INTERNATIONALIZED.normalize(text).toString());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "a@x\u3002|'a@x\u3002'",
      "a@\u3002com|'a@\u3002com'",
      "a@\uFF0E\uFF0E|'a@\uFF0E\uFF0E'",
  })
  void testAnIdnFullStopNeitherStartsNorEndsADomain(String text, String expected) {
    Assertions.assertEquals(expected, INTERNATIONALIZED.normalize(text).toString());
  }

  @Test
  void testIdnFullStopsMapBackToTheAddress() {
    final String text = "an user@example\u3002com\u3002";

    Assertions.assertEquals(List.of(new Span(3, 19, BoundedUrlCharSequenceNormalizer.TYPE_EMAIL)),
        INTERNATIONALIZED.find(text));
    Assertions.assertEquals(List.of(new Span(3, 15, BoundedUrlCharSequenceNormalizer.TYPE_EMAIL)),
        ASCII.find(text));
  }

  @Test
  void testTheDomainNeedsTwoCodePoints() {
    Assertions.assertEquals("a@\u00E9", INTERNATIONALIZED.normalize("a@\u00E9").toString());
    Assertions.assertEquals("a@\uD835\uDC00", INTERNATIONALIZED.normalize("a@\uD835\uDC00").toString());
    Assertions.assertEquals(" ", INTERNATIONALIZED.normalize("a@\uD835\uDC00\uD835\uDC01").toString());
  }

  @Test
  void testSymbolsAndUnpairedSurrogatesEndTheAddress() {
    Assertions.assertEquals("\u00A9 \uD800 ok",
        INTERNATIONALIZED.normalize("\u00A9a@b.c\uD800 ok").toString());
    Assertions.assertEquals("\u3001 \u3002",
        INTERNATIONALIZED.normalize("\u3001a@\u00E9x\u3002").toString());
  }

  @Test
  void testTextWithoutSpacesRunsIntoTheAddress() {
    final String text = "\u9023\u7D61\u306F\u7530\u4E2D@example.com\u307E\u3067";

    Assertions.assertEquals(" ", INTERNATIONALIZED.normalize(text).toString());
    Assertions.assertSame(text, ASCII.normalize(text));
  }

  @Test
  void testFindAndAlignmentUseTheSameScan() {
    final String text = "an Jos\u00E9@example.com";

    Assertions.assertEquals(List.of(new Span(3, 19, BoundedUrlCharSequenceNormalizer.TYPE_EMAIL)),
        INTERNATIONALIZED.find(text));
    Assertions.assertEquals(new Span(3, 19),
        INTERNATIONALIZED.normalizeAligned(text).toOriginalSpan(3, 4));
  }

  @Test
  void testWithIsIdempotentAndShared() {
    Assertions.assertSame(INTERNATIONALIZED, INTERNATIONALIZED.withInternationalizedAddresses());
    Assertions.assertSame(INTERNATIONALIZED,
        BoundedUrlCharSequenceNormalizer.getInstance().withInternationalizedAddresses());
    Assertions.assertNotSame(ASCII, INTERNATIONALIZED);
    Assertions.assertFalse(ASCII.internationalizedAddresses());
    Assertions.assertTrue(INTERNATIONALIZED.internationalizedAddresses());
  }

  @Test
  void testDeserializationYieldsTheSharedInstance() throws IOException, ClassNotFoundException {
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream output = new ObjectOutputStream(bytes)) {
      output.writeObject(INTERNATIONALIZED);
    }
    try (ObjectInputStream input = new ObjectInputStream(
        new ByteArrayInputStream(bytes.toByteArray()))) {
      Assertions.assertSame(INTERNATIONALIZED, input.readObject());
    }
  }
}
