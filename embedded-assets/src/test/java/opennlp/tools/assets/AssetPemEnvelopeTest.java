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

package opennlp.tools.assets;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests the textual envelope syntax of
 * <a href="https://www.rfc-editor.org/rfc/rfc7468.html#section-3">RFC 7468 section 3</a>:
 * line breaks, the whitespace the {@code textualmsg} grammar permits, padding and the
 * 64-character line limit.
 */
public class AssetPemEnvelopeTest {

  private static final String BEGIN = "-----BEGIN CERTIFICATE-----";
  private static final String END = "-----END CERTIFICATE-----";

  /** 96 bytes: two full 64-character lines of base64. */
  private static final byte[] CONTENT = content(96);

  private final AssetDetector detector = new CursorAssetDetector();

  /**
   * Builds placeholder DER-like content, not a certificate.
   *
   * @param length The byte count.
   * @return Bytes starting with a SEQUENCE tag.
   */
  private static byte[] content(int length) {
    final byte[] bytes = new byte[length];
    for (int i = 0; i < length; i++) {
      bytes[i] = (byte) (i * 37 + 11);
    }
    bytes[0] = 0x30;
    return bytes;
  }

  /**
   * Encodes content as PEM body lines of 64 characters.
   *
   * @param bytes The content.
   * @return The body lines.
   */
  private static List<String> lines(byte[] bytes) {
    final String encoded = Base64.getEncoder().encodeToString(bytes);
    final List<String> lines = new ArrayList<>();
    for (int i = 0; i < encoded.length(); i += 64) {
      lines.add(encoded.substring(i, Math.min(encoded.length(), i + 64)));
    }
    return lines;
  }

  /**
   * Checks that the text holds one certificate envelope from {@code BEGIN} to {@code END},
   * that its payload starts and ends at a base64 character, and that it decodes to the
   * content.
   *
   * @param text The text.
   * @param bytes The expected content.
   */
  private void assertEnvelope(String text, byte[] bytes) {
    final List<EmbeddedAsset> assets = detector.detect(text);
    assertEquals(1, assets.size(), text);
    final EmbeddedAsset asset = assets.get(0);
    assertEquals("pem-cert", asset.format());
    assertEquals(text.indexOf(BEGIN), asset.span().getStart());
    assertEquals(text.indexOf(END) + END.length(), asset.span().getEnd());
    final String encoded = Base64.getEncoder().encodeToString(bytes);
    assertEquals(encoded.charAt(0), text.charAt(asset.payload().getStart()));
    assertEquals(encoded.charAt(encoded.length() - 1), text.charAt(asset.payload().getEnd() - 1));
    assertEquals(bytes.length, asset.decodedLength());
    assertArrayEquals(bytes, asset.decode(text));
  }

  /**
   * Envelopes whose boundaries and body lines carry the trailing spaces and tabs, blank
   * lines before the body, and line breaks that the {@code textualmsg} grammar permits.
   *
   * @return A name and the envelope text.
   */
  private static Stream<Arguments> permittedForms() {
    final List<String> body = lines(CONTENT);
    return Stream.of(
        Arguments.of("LF", BEGIN + "\n" + String.join("\n", body) + "\n" + END + "\n"),
        Arguments.of("CRLF", BEGIN + "\r\n" + String.join("\r\n", body) + "\r\n" + END),
        Arguments.of("spaces after BEGIN",
            BEGIN + "  \n" + String.join("\n", body) + "\n" + END),
        Arguments.of("tab after END",
            BEGIN + "\n" + String.join("\n", body) + "\n" + END + "\t\nnext line"),
        Arguments.of("spaces after END at the end of the text",
            BEGIN + "\n" + String.join("\n", body) + "\n" + END + "   "),
        Arguments.of("spaces after body lines",
            BEGIN + "\n" + String.join(" \n", body) + "\t \n" + END),
        Arguments.of("spaces after body lines with CRLF",
            BEGIN + "\r\n" + String.join("  \r\n", body) + " \r\n" + END + " \r\n"),
        Arguments.of("blank lines before the body",
            BEGIN + "\n\n \r\n" + String.join("\n", body) + "\n" + END),
        Arguments.of("explanatory text around the envelope",
            "Subject: example\n" + BEGIN + "\n" + String.join("\n", body) + "\n" + END
                + "\nIssuer: example"));
  }

  /**
   * Reports each permitted form as one envelope with an exact span and payload.
   *
   * @param name The form.
   * @param text The envelope text.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("permittedForms")
  void testPermittedForm(String name, String text) {
    assertEnvelope(text, CONTENT);
  }

  /**
   * Envelopes outside the grammar, each rejected as a whole.
   *
   * @return A name and the envelope text.
   */
  private static Stream<Arguments> rejectedForms() {
    final List<String> body = lines(CONTENT);
    final String joined = String.join("\n", body);
    return Stream.of(
        Arguments.of("space inside a body line",
            BEGIN + "\n" + body.get(0).substring(0, 10) + " " + body.get(0).substring(10)
                + "\n" + body.get(1) + "\n" + END),
        Arguments.of("space before a later body line",
            BEGIN + "\n" + body.get(0) + "\n " + body.get(1) + "\n" + END),
        Arguments.of("text after END", BEGIN + "\n" + joined + "\n" + END + " trailing"),
        Arguments.of("text after BEGIN", BEGIN + " x\n" + joined + "\n" + END),
        Arguments.of("text before BEGIN on its line", "x " + BEGIN + "\n" + joined + "\n" + END),
        Arguments.of("blank line inside the body",
            BEGIN + "\n" + body.get(0) + "\n\n" + body.get(1) + "\n" + END),
        Arguments.of("no body", BEGIN + "\n" + END),
        Arguments.of("no end line", BEGIN + "\n" + joined + "\n"),
        Arguments.of("other end label", BEGIN + "\n" + joined + "\n-----END PUBLIC KEY-----"),
        Arguments.of("end marker inside a line", BEGIN + "\n" + joined + END),
        Arguments.of("line of 65 characters",
            BEGIN + "\n" + body.get(0) + body.get(1).charAt(0) + "\n" + body.get(1).substring(1)
                + "\n" + END),
        Arguments.of("CR alone as line break", BEGIN + "\r" + String.join("\r", body) + "\r" + END));
  }

  /**
   * Rejects each envelope outside the grammar.
   *
   * @param name The form.
   * @param text The envelope text.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("rejectedForms")
  void testRejectedForm(String name, String text) {
    assertTrue(detector.detect(text).stream().noneMatch(a -> a.format().startsWith("pem")),
        name);
  }

  /**
   * Accepts each padding length and body lines of up to 64 characters, including a final
   * line of a single group.
   *
   * @param length The content length in bytes.
   */
  @ParameterizedTest
  @ValueSource(ints = {1, 2, 3, 46, 47, 48, 49, 50, 51})
  void testPaddingAndLastLineLengths(int length) {
    final byte[] bytes = content(length);
    assertEnvelope(BEGIN + "\n" + String.join("\n", lines(bytes)) + "\n" + END, bytes);
  }

  /** Padding must come last: base64 after a padded line rejects the envelope. */
  @Test
  void testPaddingBeforeMoreBodyIsRejected() {
    final String padded = Base64.getEncoder().encodeToString(
        "AB".getBytes(StandardCharsets.US_ASCII));
    assertTrue(detector.detect(BEGIN + "\n" + padded + "\nAAAA\n" + END).isEmpty());
    assertTrue(detector.detect(BEGIN + "\n" + padded + "AA\n" + END).isEmpty());
  }

  /** Two envelopes in a row are both reported, each with its own span. */
  @Test
  void testConsecutiveEnvelopes() {
    final String envelope = BEGIN + "\n" + String.join("\n", lines(CONTENT)) + "\n" + END;
    final String text = envelope + "\n" + envelope + "\n";

    final List<EmbeddedAsset> assets = detector.detect(text);

    assertEquals(2, assets.size());
    assertEquals(0, assets.get(0).span().getStart());
    assertEquals(envelope.length() + 1, assets.get(1).span().getStart());
    assertArrayEquals(CONTENT, assets.get(1).decode(text));
  }
}
