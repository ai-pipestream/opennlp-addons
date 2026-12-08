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
package opennlp.subword.sentencepiece;

import java.util.HexFormat;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the UTF-8 sequence rules of the normalizer: walking bytes with
 * {@link SentencePieceNormalizer#sequenceLength(byte[], int, int)} and replacing each maximal
 * subpart of a malformed sequence with U+FFFD, as the Unicode Standard recommends. The expected
 * texts are those of Python's {@code bytes.decode("utf-8", "replace")}, which follows that
 * practice; the JDK decoder differs from it for the start of an encoded surrogate.
 */
class SentencePieceNormalizerTest {

  /**
   * Decodes bytes one sequence at a time with the normalizer's rules.
   *
   * @param bytes The bytes.
   * @return The decoded text.
   */
  private String decode(byte[] bytes) {
    final StringBuilder out = new StringBuilder();
    int at = 0;
    while (at < bytes.length) {
      final int length = SentencePieceNormalizer.sequenceLength(bytes, at, bytes.length);
      out.appendCodePoint(length > 0
          ? SentencePieceNormalizer.codePointAt(bytes, at, length) : 0xFFFD);
      at += Math.abs(length);
    }
    return out.toString();
  }

  /**
   * Checks well-formed sequences of each length, and malformed ones: an overlong form, a
   * surrogate, a value past U+10FFFF, lead bytes no sequence starts with, a truncated sequence,
   * and a sequence cut short by an ASCII byte.
   *
   * @param hex     The bytes in hexadecimal.
   * @param length  The expected result of {@code sequenceLength} at the first byte.
   * @param decoded The expected text.
   */
  @ParameterizedTest
  @CsvSource({
      "41, 1, A",
      "c3a9, 2, \u00e9",
      "e29681, 3, \u2581",
      "f09f8d95, 4, \ud83c\udf55",
      "c080, -1, \ufffd\ufffd",
      "e0809f, -1, \ufffd\ufffd\ufffd",
      "eda080, -1, \ufffd\ufffd\ufffd",
      "f0808080, -1, \ufffd\ufffd\ufffd\ufffd",
      "f4908080, -1, \ufffd\ufffd\ufffd\ufffd",
      "f8888080, -1, \ufffd\ufffd\ufffd\ufffd",
      "ff, -1, \ufffd",
      "80, -1, \ufffd",
      "c2, -1, \ufffd",
      "e296, -2, \ufffd",
      "e29662, -2, \ufffdb",
      "f09f8d, -3, \ufffd"})
  void testSequenceLengthAndDecoding(String hex, int length, String decoded) {
    final byte[] bytes = HexFormat.of().parseHex(hex);

    assertEquals(length, SentencePieceNormalizer.sequenceLength(bytes, 0, bytes.length));
    assertEquals(decoded, decode(bytes));
  }
}
