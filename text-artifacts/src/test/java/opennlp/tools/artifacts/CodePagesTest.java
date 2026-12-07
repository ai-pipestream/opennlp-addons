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

package opennlp.tools.artifacts;

import java.nio.charset.Charset;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/** Checks the code page tables against the decoders of the Java runtime. */
class CodePagesTest {

  @Test
  void testWindows1252MatchesTheRuntimeDecoder() {
    final Charset charset = Charset.forName("windows-1252");
    for (int b = 0; b <= 0xFF; b++) {
      final char decoded = new String(new byte[] {(byte) b}, charset).charAt(0);
      if (decoded == 0xFFFD) {
        // An undefined byte: the ISO-8859-1 fallback keeps it as a C1 control.
        Assertions.assertEquals(b, CodePages.windows1252((char) b), "byte " + b);
      } else {
        Assertions.assertEquals(b, CodePages.windows1252(decoded), "byte " + b);
      }
    }
    Assertions.assertEquals(-1, CodePages.windows1252((char) 0x2260));
  }

  @Test
  void testMacRomanMatchesTheRuntimeDecoder() {
    Assumptions.assumeTrue(Charset.isSupported("x-MacRoman"));
    final Charset charset = Charset.forName("x-MacRoman");
    for (int b = 0; b <= 0xFF; b++) {
      final char decoded = new String(new byte[] {(byte) b}, charset).charAt(0);
      Assertions.assertEquals(b, CodePages.macRoman(decoded), "byte " + b);
    }
    Assertions.assertEquals(-1, CodePages.macRoman((char) 0x0080));
    Assertions.assertEquals(-1, CodePages.macRoman((char) 0x00A4));
  }
}
