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
import static org.junit.jupiter.api.Assertions.assertFalse;

/** Tests complete payload syntax after a recognized file header. */
public class AssetTransportValidationTest {

  private static final String PDF = Base64.getEncoder().encodeToString(
      ("%PDF-1.7" + "a".repeat(40)).getBytes(StandardCharsets.US_ASCII));
  private static final String JWT_HEADER = AssetTestSupport.segment("{\"alg\":\"HS256\"}");
  private static final String JWT_CLAIMS = AssetTestSupport.segment("{\"sub\":\"123\"}");
  private static final String DATA_PREFIX = "data:application/pdf;base64,";

  private final AssetDetector detector = new CursorAssetDetector();

  /** @return Invalid payload suffixes after the header-decoding window. */
  static Stream<Arguments> invalidPayloads() {
    return Stream.of(
        Arguments.of("padding after a complete group", PDF + "="),
        Arguments.of("padding count inconsistent with length", PDF + "AA="),
        Arguments.of("mixed alphabets", PDF + "+_AA"),
        Arguments.of("wrapped URL alphabet", PDF + "\r\nAA-_"));
  }

  /**
   * Rejects malformed bare payloads after a recognized prefix.
   *
   * @param name The malformed encoding case.
   * @param encoded The complete candidate payload.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("invalidPayloads")
  void testMalformedBarePayloadIsNotReported(String name, String encoded) {
    assertEquals(List.of(), detector.detect(encoded), name);
  }

  /**
   * Applies the same payload validation inside a data URI.
   *
   * @param suffix The invalid suffix after a recognizable header.
   */
  @ParameterizedTest
  @ValueSource(strings = {"=", "AA=", "+_AA"})
  void testMalformedDataPayloadIsNotReported(String suffix) {
    assertEquals(List.of(), detector.detect(DATA_PREFIX + PDF + suffix));
  }

  /**
   * Keeps decodable suffixes and reports their exact decoded length.
   *
   * @param suffix The valid payload suffix.
   */
  @ParameterizedTest
  @ValueSource(strings = {"", "AA", "AAA", "AA==", "AAA=", "+/AA", "-_AA"})
  void testValidPayloadSuffixesDecodeWithAccurateLength(String suffix) {
    final String encoded = PDF + suffix;
    final List<EmbeddedAsset> assets = detector.detect(encoded);
    assertEquals(1, assets.size());
    final EmbeddedAsset asset = assets.get(0);
    final byte[] expected = suffix.indexOf('-') >= 0
        ? Base64.getUrlDecoder().decode(encoded) : Base64.getDecoder().decode(encoded);
    assertEquals(encoded.length(), asset.payload().getEnd());
    assertEquals(expected.length, asset.decodedLength());
    assertArrayEquals(expected, asset.decode(encoded));
  }

  /**
   * Recognizes typed payloads shorter than one base64 group.
   *
   * @param value The text to encode.
   */
  @ParameterizedTest
  @ValueSource(strings = {"A", "AB", "ABC"})
  void testShortDataPayloadsAreDetected(String value) {
    final byte[] bytes = value.getBytes(StandardCharsets.US_ASCII);
    final String text = "data:text/plain;base64," + Base64.getEncoder().encodeToString(bytes);
    final List<EmbeddedAsset> assets = detector.detect(text);
    assertEquals(1, assets.size());
    assertEquals("plain", assets.get(0).format());
    assertEquals(bytes.length, assets.get(0).decodedLength());
    assertArrayEquals(bytes, assets.get(0).decode(text));
  }

  /** Retains MIME parameters without including them in the format name. */
  @Test
  void testDataMediaTypeParametersAreNotPartOfTheFormat() {
    final String text = "data:text/plain;charset=UTF-8;base64,SGVsbG8=";
    final List<EmbeddedAsset> assets = detector.detect(text);
    assertEquals(1, assets.size());
    assertEquals("plain", assets.get(0).format());
    assertEquals("text/plain;charset=UTF-8", assets.get(0).mediaType());
  }

  /**
   * Rejects impossible base64url lengths and padding in JWT signatures.
   *
   * @param signature The invalid encoded signature.
   */
  @ParameterizedTest
  @ValueSource(strings = {"A", "AAAAA", "AAAA=", "AAAA=="})
  void testMalformedJwtSignatureEncodingIsRejected(String signature) {
    final String text = JWT_HEADER + "." + JWT_CLAIMS + "." + signature;
    assertFalse(detector.detect(text).stream()
        .anyMatch(asset -> EmbeddedAsset.FORMAT_JWT.equals(asset.format())));
  }

  /**
   * Accepts each possible unpadded base64url remainder.
   *
   * @param signature The encoded signature.
   */
  @ParameterizedTest
  @ValueSource(strings = {"AA", "AAA", "AAAA"})
  void testUnpaddedJwtSignatureLengthsAreAccepted(String signature) {
    final String text = JWT_HEADER + "." + JWT_CLAIMS + "." + signature;
    final List<EmbeddedAsset> assets = detector.detect(text);
    assertEquals(1, assets.size());
    assertEquals(EmbeddedAsset.FORMAT_JWT, assets.get(0).format());
    assertEquals(text.length(), assets.get(0).span().getEnd());
  }

  /**
   * Each JWT segment is bounded to 16 KiB of encoded text: a claims segment of 16384
   * characters is accepted and one of 16386 characters is not.
   *
   * @param filler The length of the claim value, giving 16384 or 16386 encoded characters.
   */
  @ParameterizedTest
  @ValueSource(ints = {12280, 12281})
  void testJwtSegmentLengthBound(int filler) {
    final String claims = AssetTestSupport.segment("{\"d\":\"" + "x".repeat(filler) + "\"}");
    final String text = JWT_HEADER + "." + claims + ".AAAA";

    final boolean reported = detector.detect(text).stream()
        .anyMatch(asset -> EmbeddedAsset.FORMAT_JWT.equals(asset.format()));

    assertEquals(claims.length() <= 16 * 1024, reported, String.valueOf(claims.length()));
  }

  /**
   * Header JSON may carry whitespace around its members, which changes the first encoded
   * character of the token.
   *
   * @param header The header JSON.
   */
  @ParameterizedTest
  @ValueSource(strings = {"{ \"alg\" : \"ES256\" }", "\n{\"alg\":\"RS256\"}\n",
      "\t{\"alg\":\"PS256\",\"kid\":\"k1\"}", " {\"typ\":\"JWT\",\"alg\":\"EdDSA\"}"})
  void testJwtHeaderWhitespace(String header) {
    final String token = AssetTestSupport.segment(header) + "." + JWT_CLAIMS + ".AAAA";

    final List<EmbeddedAsset> assets = detector.detect("Bearer " + token);

    assertEquals(1, assets.size());
    assertEquals(EmbeddedAsset.FORMAT_JWT, assets.get(0).format());
  }

  /**
   * Tokens whose header or claims do not satisfy the structure checks are not reported.
   *
   * @param name The violation.
   * @param text The token text.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("invalidTokens")
  void testInvalidJwtStructureIsRejected(String name, String text) {
    assertFalse(detector.detect(text).stream()
        .anyMatch(asset -> EmbeddedAsset.FORMAT_JWT.equals(asset.format())), name);
  }

  /** @return Token texts with a structural violation each. */
  static Stream<Arguments> invalidTokens() {
    final String signature = ".AAAA";
    return Stream.of(
        Arguments.of("alg is a number",
            AssetTestSupport.segment("{\"alg\":256}") + "." + JWT_CLAIMS + signature),
        Arguments.of("alg appears twice",
            AssetTestSupport.segment("{\"alg\":\"HS256\",\"alg\":\"none\"}") + "."
                + JWT_CLAIMS + signature),
        Arguments.of("alg only in a nested object",
            AssetTestSupport.segment("{\"h\":{\"alg\":\"HS256\"}}") + "." + JWT_CLAIMS
                + signature),
        Arguments.of("claims are an array",
            JWT_HEADER + "." + AssetTestSupport.segment("[1,2]") + signature),
        Arguments.of("claims are not UTF-8",
            JWT_HEADER + "." + AssetTestSupport.encode(new byte[] {'{', '"', (byte) 0xff,
                '"', ':', '1', '}'}, "url") + signature),
        Arguments.of("five segments of an encrypted token",
            JWT_HEADER + "." + JWT_CLAIMS + ".AAAA.AAAA.AAAA"),
        Arguments.of("padding after the signature", JWT_HEADER + "." + JWT_CLAIMS + ".AAAA="),
        Arguments.of("dot before the token", "." + JWT_HEADER + "." + JWT_CLAIMS + signature),
        Arguments.of("unsecured token with a signature",
            AssetTestSupport.segment("{\"alg\":\"none\"}") + "." + JWT_CLAIMS + signature));
  }
}
