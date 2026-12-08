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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Checks the shared {@code \fsa} signature check of both automaton formats. */
class FsaHeaderTest {

  /**
   * Data without the signature and a version byte is not an automaton, also when a UTF-8
   * byte order mark precedes the signature.
   *
   * @param data The data, as ISO-8859-1 text.
   */
  @ParameterizedTest
  @ValueSource(strings = {"", "\\", "\\fs", "\\fsa", "/fsa\u0005", "\\FSA\u0005",
      "\\fsb\u0005", "\u00ef\u00bb\u00bf\\fsa\u0005"})
  void testRejectsDataWithoutSignature(String data) {
    final byte[] bytes = data.getBytes(StandardCharsets.ISO_8859_1);
    assertEquals("not an FSA automaton: bad magic header", assertThrows(
        InvalidFormatException.class,
        () -> FsaSequenceReader.read(new ByteArrayInputStream(bytes))).getMessage());
  }

  /** The signature is checked byte by byte. */
  @Test
  void testSignatureIsChecked() {
    final byte[] valid = FsaTestData.singleSequence(new byte[] {'a'});
    assertDoesNotThrow(() -> FsaSequenceReader.read(new ByteArrayInputStream(valid)));
    valid[0] = 'x';
    assertEquals("not an FSA automaton: bad magic header", assertThrows(IOException.class,
        () -> FsaSequenceReader.read(new ByteArrayInputStream(valid))).getMessage());
  }

  /** A null stream is rejected by the dispatcher. */
  @Test
  void testNullStream() {
    assertEquals("in must not be null", assertThrows(IllegalArgumentException.class,
        () -> FsaSequenceReader.read(null)).getMessage());
  }
}
