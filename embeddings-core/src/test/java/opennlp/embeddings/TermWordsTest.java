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
package opennlp.embeddings;

import java.util.List;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** The word splitting shared by the term table and the vocabulary learner. */
class TermWordsTest {

  @Test
  void testSplitsAndFoldsLetterOrDigitRuns() {
    assertEquals(List.of("writ", "of", "habeas", "corpus", "2nd", "café"),
        TermWords.of("Writ of Habeas-Corpus (2nd) CAFÉ!"));
  }

  @Test
  void testJoinedWordsAreTheNormalizedTerm() {
    final String text = "  Habeas CORPUS. ";
    assertEquals(TermTable.normalizeTerm(text), String.join(" ", TermWords.of(text)));
  }

  @Test
  void testTextWithoutWordsHasNone() {
    assertEquals(List.of(), TermWords.of(" -- ... "));
  }

  @Test
  void testRejectsNullText() {
    assertEquals("text must not be null",
        assertThrows(IllegalArgumentException.class, () -> TermWords.of(null)).getMessage());
  }
}
