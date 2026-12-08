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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Runs the examples of the manual chapter {@code morfologik-fsa.xml} for
 * {@link FsaSequenceReader}: the section on reading the automaton. The examples read the same
 * ISO-8859-1 dictionary in the CFSA2 and in the FSA5 format, so both give the same values.
 */
class FsaSequenceReaderUsageExampleTest {

  /**
   * The example that lists every sequence and the sequences after a prefix.
   *
   * @param base64 The automaton fixture.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  @ParameterizedTest
  @ValueSource(strings = {FsaTestData.DICTIONARY_BASE64, FsaTestData.FSA5_DICTIONARY_BASE64})
  void testSequencesAndSuffixes(String base64) throws IOException {
    final FsaSequenceReader automaton = FsaSequenceReader.read(FsaTestData.stream(base64));

    final List<String> sequences = new ArrayList<>();
    automaton.forEachSequence(
        bytes -> sequences.add(new String(bytes, StandardCharsets.ISO_8859_1)));
    Assertions.assertEquals(
        List.of("cat+A+NN", "cats+B+NNS", "dogs+B+NNS", "mice+Douse+NN"), sequences);

    final List<String> suffixes = new ArrayList<>();
    automaton.forEachSuffix("cat".getBytes(StandardCharsets.ISO_8859_1),
        bytes -> suffixes.add(new String(bytes, StandardCharsets.ISO_8859_1)));
    Assertions.assertEquals(List.of("+A+NN", "s+B+NNS"), suffixes);
  }
}
