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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Checks the precompiled character map of hand-encoded models: which maps load, and how their
 * rules rewrite text. The expected outputs are those of the reference sentencepiece library for
 * the same maps.
 */
class SentencePieceCharsMapTest {

  private static final byte[] X = "x\0".getBytes(StandardCharsets.US_ASCII);

  private static final int LEAF = 1 << 31;
  private static final int HAS_LEAF = 1 << 8;
  private static final String INVALID_ROOT =
      "The precompiled character map trie has an invalid root unit.";

  /**
   * Builds a unigram model over a few letters with the given character map.
   *
   * @param charsMap The serialized character map.
   * @return The model builder.
   */
  private ModelProtoBuilder model(byte[] charsMap) {
    return new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", -1)
        .normal("b", -2)
        .normal("c", -2)
        .normal("▁", -1)
        .charsMap(charsMap);
  }

  /**
   * The rule for "a" ends at a unit that is no leaf but whose bits, read as a replacement offset,
   * lie past the replacement strings even when added to the trie size. The trie needs 2^21 units
   * for that unit to keep its children inside it. Such a value names no replacement, so "a" stays.
   */
  @Test
  void testReplacementOffsetNearIntegerMaxValueIsNoRule() throws IOException {
    final int[] units = new int[1 << 21];
    System.arraycopy(ModelProtoBuilder.ruleForA(0), 0, units, 0, 256);
    units[0x10] = 0x7F800000;
    final SentencePieceTokenizer tokenizer =
        model(ModelProtoBuilder.charsMap(units, X)).load();

    assertEquals("▁abc▁a", tokenizer.normalize("abc a").toString());
  }

  /**
   * A rule may write bytes that are not UTF-8; the reference loads such a map and writes the bytes
   * as they are. A Java string cannot hold them, so each maximal malformed run becomes one U+FFFD,
   * as {@code new String(bytes, UTF_8)} decodes it, and the alignment covers the same text.
   */
  @Test
  void testReplacementThatIsNotUtf8BecomesReplacementCharacter() throws IOException {
    final byte[] truncatedSpaceSymbol = {(byte) 0xE2, (byte) 0x96, 0};
    final SentencePieceTokenizer tokenizer = model(ModelProtoBuilder.charsMap(
        ModelProtoBuilder.ruleForA(LEAF), truncatedSpaceSymbol)).load();

    final AlignedText aligned = tokenizer.normalizeAligned("abc a");

    assertEquals("\u2581\uFFFDbc\u2581\uFFFD", aligned.normalizedString());
    assertEquals(aligned.normalizedString(), tokenizer.normalize("abc a").toString());
    assertEquals(new Span(0, 1), aligned.toOriginalSpan(1, 2));
    assertEquals(new Span(4, 5), aligned.toOriginalSpan(5, 6));
  }

  /**
   * Character maps that the reference library refuses on load, with the reason given here.
   *
   * @return The trie units, and the message the load fails with.
   */
  static Stream<Arguments> refusedMaps() {
    final int[] noRootOffset = new int[256];
    final int[] labeledRoot = ModelProtoBuilder.ruleForA(LEAF);
    labeledRoot[0] |= 'A';
    final int[] rootWithLeaf = ModelProtoBuilder.ruleForA(LEAF);
    rootWithLeaf[0] |= HAS_LEAF;
    final int[] leafRoot = ModelProtoBuilder.ruleForA(LEAF);
    leafRoot[0] |= LEAF;
    // Units no key reaches are checked too.
    final int[] strayUnitOutside = ModelProtoBuilder.ruleForA(LEAF);
    strayUnitOutside[0x80] = 5 | 1000 << 10;
    final int[] strayLeafPastReplacements = ModelProtoBuilder.ruleForA(LEAF);
    strayLeafPastReplacements[0x81] = LEAF | 5;
    return Stream.of(
        Arguments.of(noRootOffset, INVALID_ROOT),
        Arguments.of(labeledRoot, INVALID_ROOT),
        Arguments.of(rootWithLeaf, INVALID_ROOT),
        Arguments.of(leafRoot, INVALID_ROOT),
        Arguments.of(strayUnitOutside,
            "The precompiled character map trie references a unit outside its 256 units."),
        Arguments.of(strayLeafPastReplacements, outsideReplacements(5)),
        Arguments.of(ModelProtoBuilder.ruleForA(LEAF | 2), outsideReplacements(2)),
        Arguments.of(ModelProtoBuilder.ruleForA(LEAF | 0x7FFFFF9B),
            outsideReplacements(0x7FFFFF9B)));
  }

  private static String outsideReplacements(int offset) {
    return "The precompiled character map trie holds the replacement offset " + offset
        + ", outside its 2 replacement bytes.";
  }

  @ParameterizedTest
  @MethodSource("refusedMaps")
  void testMapTheReferenceRefusesIsRejectedOnLoad(int[] units, String message) {
    final ModelProtoBuilder model = model(ModelProtoBuilder.charsMap(units, X));

    final InvalidFormatException e = assertThrows(InvalidFormatException.class, model::load);

    assertEquals(message, e.getMessage());
  }
}
