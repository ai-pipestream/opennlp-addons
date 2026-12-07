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

import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;

/** Tests word-bounded deny-list matching. */
class DenyListPiiExtractorTest {

  private static final String TYPE = "codename";

  private List<String> found(DenyListPiiExtractor extractor, String text) {
    return extractor.extract(text).stream()
        .map(m -> text.substring(m.span().getStart(), m.span().getEnd())).toList();
  }

  @Test
  void testReportsTermsAtWordBoundaries() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("Bluebird", "Project Atlas"));
    final String text = "Bluebird met Project Atlas, not Bluebirds or xBluebird.";

    final List<PiiMention> mentions = extractor.extract(text);

    Assertions.assertEquals(List.of("Bluebird", "Project Atlas"), found(extractor, text));
    Assertions.assertEquals(new PiiMention(new Span(0, 8), TYPE, "Bluebird"), mentions.get(0));
    Assertions.assertEquals("Project Atlas", mentions.get(1).normalized());
  }

  @Test
  void testPrefersTheLongestTermAtAPosition() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("Atlas", "Atlas Prime", "Prime"));

    Assertions.assertEquals(List.of("Atlas Prime"), found(extractor, "Atlas Prime"));
    Assertions.assertEquals(List.of("Atlas", "Prime"), found(extractor, "Atlas Primer Prime"));
  }

  @Test
  void testIgnoringCaseKeepsOriginalOffsets() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE,
        List.of("İstanbul Office", "ÆON"), true);
    final String text = "the i̇stanbul office and æon, İSTANBUL OFFICE";

    final List<PiiMention> mentions = extractor.extract(text);

    Assertions.assertEquals(List.of("æon", "İSTANBUL OFFICE"), found(extractor, text));
    Assertions.assertEquals("ÆON", mentions.get(0).normalized());
  }

  @Test
  void testCaseSensitiveByDefault() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of("Atlas"));

    Assertions.assertTrue(extractor.extract("atlas ATLAS").isEmpty());
  }

  @Test
  void testSupplementaryCharactersAndEmptyText() {
    final DenyListPiiExtractor extractor = new DenyListPiiExtractor(TYPE, List.of("𝕒𝕓"));

    Assertions.assertEquals(List.of("𝕒𝕓"), found(extractor, "x 𝕒𝕓 y"));
    Assertions.assertTrue(extractor.extract("").isEmpty());
  }

  @Test
  void testRejectsInvalidArguments() {
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(" ", List.of("a")));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, List.of()));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, List.of(" ")));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DenyListPiiExtractor(TYPE, List.of("a")).extract(null));
  }
}
