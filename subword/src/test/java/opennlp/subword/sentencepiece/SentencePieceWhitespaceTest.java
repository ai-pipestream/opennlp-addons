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
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.tokenize.SubwordPiece;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the four whitespace switches of a model in every combination, on a hand-encoded unigram
 * model over {@code a}, {@code b}, U+2581 and a space. The expected normalized texts, ids and
 * spans are those of the reference sentencepiece library for the input {@code "  a  b "}.
 */
class SentencePieceWhitespaceTest {

  private static final String INPUT = "  a  b ";

  /**
   * Encodes the input under one combination of the switches.
   *
   * @param addDummyPrefix          {@code NormalizerSpec.add_dummy_prefix}.
   * @param removeExtraWhitespaces  {@code NormalizerSpec.remove_extra_whitespaces}.
   * @param escapeWhitespaces       {@code NormalizerSpec.escape_whitespaces}.
   * @param treatWhitespaceAsSuffix {@code TrainerSpec.treat_whitespace_as_suffix}.
   * @param normalized              The normalized text, with {@code _} for U+2581 and {@code ~}
   *                                for a space.
   * @param pieces                  The pieces as {@code id:start:end}, separated by spaces.
   */
  @ParameterizedTest
  @CsvSource({
      "true, true, true, true, a_b_, 1:2:3 3:3:5 2:5:6 3:6:6",
      "true, true, true, false, _a_b, 3:2:2 1:2:3 3:3:5 2:5:6",
      "true, true, false, true, a~b~, 1:2:3 4:3:5 2:5:6 4:6:6",
      "true, true, false, false, ~a~b, 4:2:2 1:2:3 4:3:5 2:5:6",
      "true, false, true, true, __a__b__, 3:0:1 3:1:2 1:2:3 3:3:4 3:4:5 2:5:6 3:6:7 3:7:7",
      "true, false, true, false, ___a__b_, 3:0:0 3:0:1 3:1:2 1:2:3 3:3:4 3:4:5 2:5:6 3:6:7",
      "true, false, false, true, ~~a~~b~~, 4:0:1 4:1:2 1:2:3 4:3:4 4:4:5 2:5:6 4:6:7 4:7:7",
      "true, false, false, false, ~~~a~~b~, 4:0:0 4:0:1 4:1:2 1:2:3 4:3:4 4:4:5 2:5:6 4:6:7",
      "false, true, true, true, a_b, 1:2:3 3:3:5 2:5:6",
      "false, true, true, false, a_b, 1:2:3 3:3:5 2:5:6",
      "false, true, false, true, a~b, 1:2:3 4:3:5 2:5:6",
      "false, true, false, false, a~b, 1:2:3 4:3:5 2:5:6",
      "false, false, true, true, __a__b_, 3:0:1 3:1:2 1:2:3 3:3:4 3:4:5 2:5:6 3:6:7",
      "false, false, true, false, __a__b_, 3:0:1 3:1:2 1:2:3 3:3:4 3:4:5 2:5:6 3:6:7",
      "false, false, false, true, ~~a~~b~, 4:0:1 4:1:2 1:2:3 4:3:4 4:4:5 2:5:6 4:6:7",
      "false, false, false, false, ~~a~~b~, 4:0:1 4:1:2 1:2:3 4:3:4 4:4:5 2:5:6 4:6:7"
  })
  void testWhitespaceSwitches(boolean addDummyPrefix, boolean removeExtraWhitespaces,
                              boolean escapeWhitespaces, boolean treatWhitespaceAsSuffix,
                              String normalized, String pieces) throws IOException {
    final SentencePieceTokenizer tokenizer = new ModelProtoBuilder()
        .piece("<unk>", 0, ModelProtoBuilder.UNKNOWN)
        .normal("a", -1)
        .normal("b", -1)
        .normal("▁", -2)
        .normal(" ", -2)
        .treatWhitespaceAsSuffix(treatWhitespaceAsSuffix)
        .addDummyPrefix(addDummyPrefix)
        .removeExtraWhitespaces(removeExtraWhitespaces)
        .escapeWhitespaces(escapeWhitespaces)
        .load();

    final List<SubwordPiece> expected = new ArrayList<>();
    for (final String piece : StringUtil.split(pieces, ' ')) {
      final String[] fields = StringUtil.split(piece, ':');
      final int id = Integer.parseInt(fields[0]);
      expected.add(new SubwordPiece(tokenizer.idToPiece(id), id, Integer.parseInt(fields[1]),
          Integer.parseInt(fields[2])));
    }
    assertEquals(expected, tokenizer.encode(INPUT));
    assertEquals(normalized.replace('_', '▁').replace('~', ' '),
        tokenizer.normalize(INPUT).toString());
  }
}
