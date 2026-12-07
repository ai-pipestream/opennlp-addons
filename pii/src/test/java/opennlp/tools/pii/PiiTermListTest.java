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

package opennlp.tools.pii;

import java.io.IOException;
import java.io.StringReader;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

/** Tests reading of allow and deny term files. */
class PiiTermListTest {

  @Test
  void testSkipsBlankAndCommentLines() throws IOException {
    final String file = "\uFEFF# known test numbers\n555-0100\r\n\n   \n  # indented comment\n"
        + "  jane@example.com  \nlast";

    Assertions.assertEquals(List.of("555-0100", "jane@example.com", "last"),
        PiiTermList.read(new StringReader(file)));
  }

  @Test
  void testEmptyInput() throws IOException {
    Assertions.assertEquals(List.of(), PiiTermList.read(new StringReader("")));
  }

  @Test
  void testRejectsNull() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> PiiTermList.read(null));
  }
}
