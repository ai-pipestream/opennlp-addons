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

package opennlp.morfologik.fsa;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

/** Tests walking a prefix of an FSA5 or CFSA2 automaton instead of enumerating it. */
class FsaSuffixTest {

  /**
   * @param base64 The automaton fixture.
   * @return A reader over it.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  private static FsaSequenceReader reader(String base64) throws IOException {
    return FsaSequenceReader.read(FsaTestData.stream(base64));
  }

  /**
   * @param reader The automaton.
   * @param prefix The prefix to walk.
   * @return The remainders after {@code prefix}, as ISO-8859-1 text.
   */
  private static List<String> suffixes(FsaSequenceReader reader, String prefix) {
    final List<String> out = new ArrayList<>();
    reader.forEachSuffix(prefix.getBytes(StandardCharsets.ISO_8859_1),
        bytes -> out.add(new String(bytes, StandardCharsets.ISO_8859_1)));
    return out;
  }

  @ParameterizedTest
  @ValueSource(strings = {FsaTestData.DICTIONARY_BASE64, FsaTestData.FSA5_DICTIONARY_BASE64})
  void testPassesTheRemaindersAfterAPrefix(String base64) throws IOException {
    final FsaSequenceReader reader = reader(base64);
    Assertions.assertEquals(List.of("Douse+NN"), suffixes(reader, "mice+"));
    Assertions.assertEquals(List.of("A+NN"), suffixes(reader, "cat+"));
    Assertions.assertEquals(List.of("+A+NN", "s+B+NNS"), suffixes(reader, "cat"));
  }

  @ParameterizedTest
  @CsvSource({"cat+A+NN, ''", "zebra+, ", "ca, t+A+NN"})
  void testHandlesAcceptedMissingAndPartialPrefixes(String prefix, String first)
      throws IOException {
    final List<String> remainders = suffixes(reader(FsaTestData.DICTIONARY_BASE64), prefix);
    if (first == null) {
      Assertions.assertEquals(List.of(), remainders);
    } else {
      Assertions.assertEquals(first, remainders.get(0));
    }
  }

  /**
   * The walk skips the entry count that automata built with the NUMBERS flag store before every
   * node, in both formats.
   *
   * @param fixture The Morfologik-built automaton.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @ParameterizedTest
  @EnumSource(FsaTestData.ExpansionFixture.class)
  void testWalksAutomataWithAndWithoutNodeNumbers(FsaTestData.ExpansionFixture fixture)
      throws IOException {
    final FsaSequenceReader reader = reader(fixture.base64());
    Assertions.assertEquals(List.of("B+NN", "B+VB", "B-alt+NN"),
        suffixes(reader, "xyxyxyxyxyxyxys+"));
    Assertions.assertEquals(List.of("s+B+NN", "s+B+VB", "s+B-alt+NN"),
        suffixes(reader, "yyyyyyyyyyyyyy"));
    Assertions.assertEquals(List.of(), suffixes(reader, "xyz"));
    Assertions.assertEquals(List.of(), suffixes(reader, "xyxyxyxyxyxyxys+B+NN+"));
  }

  @Test
  void testRejectsInvalidArguments() throws IOException {
    final FsaSequenceReader reader = reader(FsaTestData.DICTIONARY_BASE64);
    Assertions.assertEquals("prefix must not be null or empty", Assertions.assertThrows(
        IllegalArgumentException.class, () -> reader.forEachSuffix(null, bytes -> { }))
        .getMessage());
    Assertions.assertEquals("prefix must not be null or empty", Assertions.assertThrows(
        IllegalArgumentException.class, () -> reader.forEachSuffix(new byte[0], bytes -> { }))
        .getMessage());
    Assertions.assertEquals("action must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> reader.forEachSuffix(new byte[] {'c'}, null))
        .getMessage());
  }
}
