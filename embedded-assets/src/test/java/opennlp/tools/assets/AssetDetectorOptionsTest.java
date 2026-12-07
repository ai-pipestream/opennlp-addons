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

import java.util.Base64;
import java.util.HexFormat;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;

/** Tests the detections that are off by default: hex dumps, unknown base64, soft breaks. */
class AssetDetectorOptionsTest {

  /** A PNG signature and IHDR chunk for a 640 x 480 image: 33 bytes. */
  private static final byte[] PNG = HexFormat.of().parseHex(
      "89504e470d0a1a0a0000000d4948445200000280000001e00806000000e9bd4d2b");

  private final CursorAssetDetector plain = new CursorAssetDetector();

  private byte[] randomBytes(int length) {
    final byte[] bytes = new byte[length];
    new Random(42).nextBytes(bytes);
    return bytes;
  }

  private String hex(String separator, String prefix) {
    final StringBuilder out = new StringBuilder();
    for (int i = 0; i < PNG.length; i++) {
      if (i > 0) {
        out.append(separator);
      }
      out.append(prefix).append(HexFormat.of().toHexDigits(PNG[i]));
    }
    return out.toString();
  }

  @ParameterizedTest
  @ValueSource(strings = {"", " ", ":", ",", ", "})
  void testHexDumpForms(String separator) {
    final String dump = hex(separator, "");
    final String text = "dump: " + dump + " end";
    final CursorAssetDetector detector = plain.withHexDumps();

    final List<EmbeddedAsset> assets = detector.detect(text);

    Assertions.assertEquals(1, assets.size());
    final EmbeddedAsset asset = assets.getFirst();
    Assertions.assertEquals(EmbeddedAsset.FORMAT_PNG, asset.format());
    Assertions.assertEquals(EmbeddedAsset.Encoding.HEX, asset.encoding());
    Assertions.assertEquals(text.indexOf(dump), asset.span().getStart());
    Assertions.assertEquals(text.indexOf(dump) + dump.length(), asset.span().getEnd());
    Assertions.assertEquals(PNG.length, asset.decodedLength());
    Assertions.assertEquals(640, asset.width());
    Assertions.assertEquals(480, asset.height());
    Assertions.assertArrayEquals(PNG, asset.decode(text));
    Assertions.assertTrue(plain.detect(text).isEmpty());
  }

  @Test
  void testPrefixedAndWrappedHexDump() {
    final String dump = hex(", ", "0x");
    final int cut = dump.indexOf("0x", dump.length() / 2);
    final String text = "byte[] png = {\n    " + dump.substring(0, cut) + "\n    "
        + dump.substring(cut) + "\n};";

    final List<EmbeddedAsset> assets = plain.withHexDumps().detect(text);

    Assertions.assertEquals(1, assets.size());
    Assertions.assertArrayEquals(PNG, assets.getFirst().decode(text));
    Assertions.assertTrue(text.substring(assets.getFirst().span().getStart(),
        assets.getFirst().span().getEnd()).startsWith("0x89"));
  }

  @Test
  void testHexWithoutSignatureOrTouchingWordIsNotADump() {
    final CursorAssetDetector detector = plain.withHexDumps();
    final String hash = HexFormat.of().formatHex(randomBytes(40));

    Assertions.assertTrue(detector.detect("sha " + hash + " ok").isEmpty());
    Assertions.assertTrue(detector.detect("x" + hex("", "") + " ok").isEmpty());
    Assertions.assertTrue(detector.detect(hex("", "") + "g").isEmpty());
    Assertions.assertTrue(detector.detect(hex(" ", "0x")).size() == 1);
    Assertions.assertTrue(detector.detect(hex(" ", "").substring(0, 60)).isEmpty());
  }

  /**
   * A run is judged from its first pair: signature bytes later in a run do not start a dump
   * of their own, while the same bytes after a break in the run do.
   */
  @Test
  void testDumpIsJudgedFromItsFirstPair() {
    final CursorAssetDetector detector = plain.withHexDumps();

    Assertions.assertTrue(detector.detect("ff ff " + hex(" ", "")).isEmpty());
    Assertions.assertTrue(detector.detect("0xff, 0xff, " + hex(", ", "0x")).isEmpty());
    final String text = "ff ff; " + hex(" ", "");
    final List<EmbeddedAsset> assets = detector.detect(text);
    Assertions.assertEquals(1, assets.size());
    Assertions.assertEquals(text.indexOf("89"), assets.getFirst().span().getStart());
  }

  /**
   * A line after a dump whose run of pairs runs into a word, such as "faded" or
   * "be careful", is prose and not part of the dump: the dump ends with the line before it.
   *
   * @param next The line after the dump.
   */
  @ParameterizedTest
  @ValueSource(strings = {"faded text", "be careful", "data:", "deadbeefs", "  faced it",
      "0xfe"})
  void testDumpEndsBeforeALineOfWords(String next) {
    final String dump = hex(" ", "");
    final String wrapped = dump.substring(0, 48) + "\r\n" + dump.substring(48);
    final CursorAssetDetector detector = plain.withHexDumps();

    for (String lines : List.of(dump, wrapped)) {
      final String text = lines + "\n" + next;

      final List<EmbeddedAsset> assets = detector.detect(text);

      Assertions.assertEquals(1, assets.size(), text);
      Assertions.assertEquals(new Span(0, lines.length()), assets.getFirst().span());
      Assertions.assertArrayEquals(PNG, assets.getFirst().decode(text));
    }
  }

  @Test
  void testMixedSeparatorsOnOneLineEndTheDump() {
    final String dump = hex(" ", "");
    final String mixed = dump.substring(0, 6) + ":" + dump.substring(7);

    Assertions.assertTrue(plain.withHexDumps().detect(mixed).isEmpty());
  }

  @Test
  void testUnknownBase64() {
    final byte[] bytes = randomBytes(48);
    final String encoded = Base64.getEncoder().encodeToString(bytes);
    final String text = "blob " + encoded + " done";
    final CursorAssetDetector detector = plain.withUnknownBase64();

    final List<EmbeddedAsset> assets = detector.detect(text);

    Assertions.assertEquals(1, assets.size());
    Assertions.assertEquals(EmbeddedAsset.FORMAT_UNKNOWN, assets.getFirst().format());
    Assertions.assertEquals("application/octet-stream", assets.getFirst().mediaType());
    Assertions.assertEquals(48, assets.getFirst().decodedLength());
    Assertions.assertArrayEquals(bytes, assets.getFirst().decode(text));
    Assertions.assertTrue(plain.detect(text).isEmpty());
  }

  @ParameterizedTest
  @ValueSource(strings = {
      "AlphanumericRunsLikeThisOneKeepGoingForAWhile2024",
      "0123456789abcdef0123456789abcdef0123456789abcdef",
      "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF",
      "path/to/some/file/that/is/rather/long/indeed/ok",
  })
  void testWordLikeRunsAreNotUnknownBase64(String run) {
    Assertions.assertTrue(plain.withUnknownBase64().detect("see " + run + " here").isEmpty());
  }

  @Test
  void testSignedRunsKeepTheirFormatWithUnknownBase64() {
    final String encoded = Base64.getEncoder().encodeToString(PNG);

    Assertions.assertEquals(EmbeddedAsset.FORMAT_PNG,
        plain.withUnknownBase64().detect(encoded).getFirst().format());
  }

  /**
   * A soft line break followed by one character, which no base64 text can end with, stays
   * outside the payload together with that character, so the payload decodes.
   */
  @Test
  void testSoftBreakBeforeADroppedCharacterStaysOutsideThePayload() {
    final byte[] bytes = new byte[96];
    System.arraycopy(PNG, 0, bytes, 0, PNG.length);
    final String encoded = Base64.getEncoder().encodeToString(bytes);
    final String text = "img " + encoded + "=\nA end";

    final List<EmbeddedAsset> assets = plain.withSoftLineBreaks().detect(text);

    Assertions.assertEquals(1, assets.size());
    Assertions.assertEquals(encoded, assets.getFirst().span().getCoveredText(text).toString());
    Assertions.assertEquals(96, assets.getFirst().decodedLength());
    Assertions.assertArrayEquals(bytes, assets.getFirst().decode(text));
  }

  @Test
  void testQuotedPrintableSoftLineBreaks() {
    final byte[] bytes = new byte[96];
    System.arraycopy(PNG, 0, bytes, 0, PNG.length);
    final String encoded = Base64.getEncoder().encodeToString(bytes);
    final String text = "img " + encoded.substring(0, 50) + "=\r\n" + encoded.substring(50, 90)
        + "=\n" + encoded.substring(90) + " end";

    final List<EmbeddedAsset> soft = plain.withSoftLineBreaks().detect(text);

    Assertions.assertEquals(1, soft.size());
    Assertions.assertEquals(EmbeddedAsset.FORMAT_PNG, soft.getFirst().format());
    Assertions.assertEquals(96, soft.getFirst().decodedLength());
    Assertions.assertArrayEquals(bytes, soft.getFirst().decode(text));
    Assertions.assertEquals(text.length() - 4, soft.getFirst().span().getEnd());
    final List<EmbeddedAsset> strict = plain.detect(text);
    Assertions.assertTrue(strict.isEmpty() || strict.getFirst().span().getEnd() < text.indexOf('='));
  }

  @Test
  void testOptionsCombineAndReturnNewDetectors() {
    final CursorAssetDetector all = plain.withHexDumps().withUnknownBase64().withSoftLineBreaks();

    Assertions.assertNotSame(plain, all);
    Assertions.assertEquals(1, all.detect(hex(":", "")).size());
    Assertions.assertTrue(plain.detect(hex(":", "")).isEmpty());
  }
}
