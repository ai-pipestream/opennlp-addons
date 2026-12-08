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
package opennlp.wordnet;

import java.io.IOException;
import java.io.InputStream;

import opennlp.tools.wordnet.LexicalKnowledgeBase;

import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * The {@code unicode-taxonomy-wn-lmf.xml} fixture shared by the expansion, typing and annotator
 * tests: small noun taxonomies in Greek ({@code t-el}), Russian ({@code t-ru}) and Japanese
 * ({@code t-ja}).
 */
final class UnicodeTaxonomyFixture {

  /** The fixture's resource name. */
  static final String RESOURCE_NAME = "unicode-taxonomy-wn-lmf.xml";

  /** Not instantiable. */
  private UnicodeTaxonomyFixture() {
  }

  /**
   * Loads one lexicon of the fixture.
   *
   * @param lexiconId The lexicon id, such as {@code t-ru}.
   * @return The lexicon's knowledge base.
   */
  static LexicalKnowledgeBase lexicon(String lexiconId) {
    try (InputStream in = UnicodeTaxonomyFixture.class.getResourceAsStream(RESOURCE_NAME)) {
      assertNotNull(in, "Fixture " + RESOURCE_NAME + " must be on the test classpath");
      return WnLmfReader.readResource(in, RESOURCE_NAME).lexicon(lexiconId).orElseThrow()
          .knowledgeBase();
    } catch (IOException e) {
      throw new IllegalStateException("Unexpected IOException from a classpath stream", e);
    }
  }
}
