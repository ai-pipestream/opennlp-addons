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

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Checks the shared {@code \fsa} signature check of both automaton formats. */
class FsaHeaderTest {

  /** Null byte arrays follow the public argument-validation contract. */
  @Test
  void testNullHeader() {
    assertThrows(IllegalArgumentException.class, () -> FsaSequenceReader.requireFsaHeader(null));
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
}
