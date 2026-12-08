/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.tools.wordnet.WordNetRelation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests extensions of lexicons in other scripts: extension lemmas fold exactly like the lemmas
 * of their base, so a query finds base and extension senses together, while entry, sense,
 * synset and lexicon ids are compared exactly.
 */
class WnLmfExtensionScriptsTest {

  private static final String SCRIPTS_FIXTURE = "unicode-wn-lmf.xml";
  private static final String EXTENSION_NAME = "scripts-extension.xml";
  private static final String GERMAN_BASE_NAME = "base-de.xml";

  /** A German base whose ids hold a precomposed umlaut. */
  private static final String GERMAN_BASE = """
      <LexicalResource>
        <Lexicon id="t-de" label="German sample" language="de" version="1">
          <LexicalEntry id="t-de-käse-n">
            <Lemma writtenForm="Käse" partOfSpeech="n"/>
            <Sense id="t-de-käse-n-1" synset="t-de-käse"/>
          </LexicalEntry>
          <Synset id="t-de-käse" partOfSpeech="n"/>
        </Lexicon>
      </LexicalResource>
      """;

  /**
   * Adds an entry that spells a base lemma differently and finds the base sense and the added
   * sense, in that order, with either spelling; the added synset keeps the lemma as written.
   *
   * @param description  What the extension's spelling varies.
   * @param baseLexicon  The id of the extended lexicon in the scripts fixture.
   * @param writtenForm  The extension lemma as written.
   * @param query        The base lemma as the base writes it.
   * @param baseSynsetId The base synset of that lemma.
   * @throws IOException If the fixture cannot be read.
   */
  @ParameterizedTest(name = "{0}")
  @CsvSource(delimiter = '|', value = {
      "Russian, capitals|t-ru|'СОБАКА'|"
          + "'собака'|t-ru-dog",
      "Greek, title case with a final sigma|t-el|'Σκύλος'|"
          + "'σκύλος'|t-el-dog",
      "Greek, underscore for the space|t-el|'θαλάσσιο"
          + "ς_ελέφαντας'|'θαλ"
          + "άσσιος ελέφαντ"
          + "ας'|t-el-seal",
      "Hindi, nukta as a combining mark|t-hi|'क़लम'|"
          + "'क़लम'|t-hi-pen",
      "Deseret, supplementary capitals|t-dsrt|'𐐔𐐊𐐘'|"
          + "'𐐼𐐲𐑀'|t-dsrt-dog",
      "Japanese, supplementary kanji|t-ja|'𩸽'|'　𩸽　'|t-ja-hokke"
  })
  void testExtensionLemmaFoldsLikeItsBase(String description, String baseLexicon,
      String writtenForm, String query, String baseSynsetId) throws IOException {
    final String extension = """
        <LexicalResource>
          <LexiconExtension id="ext" label="ext" language="und" version="1">
            <Extends ref="%s" version="1"/>
            <LexicalEntry id="ext-entry">
              <Lemma writtenForm="%s" partOfSpeech="n"/>
              <Sense id="ext-sense" synset="ext-synset"/>
            </LexicalEntry>
            <Synset id="ext-synset" partOfSpeech="n"/>
          </LexiconExtension>
        </LexicalResource>
        """.formatted(baseLexicon, writtenForm);
    final LexicalKnowledgeBase lexicon = compose(extension, scriptsResolver());

    assertEquals(List.of(baseSynsetId, "ext-synset"), ids(lexicon.lookup(query, WordNetPOS.NOUN)));
    assertEquals(List.of(baseSynsetId, "ext-synset"),
        ids(lexicon.lookup(writtenForm, WordNetPOS.NOUN)));
    assertEquals(List.of(writtenForm), lexicon.synset("ext-synset").orElseThrow().lemmas());
  }

  /**
   * Resolves an external declaration whose id matches a base id exactly, umlaut included.
   *
   * @throws IOException If composition fails.
   */
  @Test
  void testExactNonAsciiIdResolves() throws IOException {
    final LexicalKnowledgeBase lexicon = compose(germanExtension(
        "<ExternalSynset id=\"t-de-käse\"/>"
        + "<LexicalEntry id=\"ext-hartkäse-n\">"
        + "<Lemma writtenForm=\"Hartkäse\" partOfSpeech=\"n\"/>"
        + "<Sense id=\"ext-hartkäse-n-1\" synset=\"ext-hartkäse\"/></LexicalEntry>"
        + "<Synset id=\"ext-hartkäse\" partOfSpeech=\"n\">"
        + "<SynsetRelation relType=\"hypernym\" target=\"t-de-käse\"/></Synset>"),
        germanResolver());

    final Synset hardCheese = lexicon.lookup("HARTKÄSE", WordNetPOS.NOUN).get(0);
    assertEquals(List.of("t-de-käse"), hardCheese.related(WordNetRelation.HYPERNYM));
  }

  /**
   * Rejects an external declaration whose id differs from the base id only by case or by
   * normalization: ids are compared exactly, never folded like lemmas.
   *
   * @param description The way the id differs.
   * @param declaration The external declaration.
   * @param message     The exact message.
   */
  @ParameterizedTest(name = "{0}")
  @CsvSource(delimiter = '|', value = {
      "synset id with a combining umlaut|<ExternalSynset id='t-de-käse'/>|"
          + "ExternalSynset t-de-käse does not resolve to a synset in base t-de version 1",
      "synset id in capitals|<ExternalSynset id='T-DE-KÄSE'/>|"
          + "ExternalSynset T-DE-KÄSE does not resolve to a synset in base t-de version 1",
      "entry id with a combining umlaut|<ExternalLexicalEntry id='t-de-käse-n'/>|"
          + "ExternalLexicalEntry t-de-käse-n does not resolve to a lexical entry in base"
          + " t-de version 1"
  })
  void testIdsAreComparedExactly(String description, String declaration, String message) {
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> compose(germanExtension(declaration), germanResolver()));
    assertEquals("Malformed WN-LMF document " + EXTENSION_NAME + " at line 1: " + message,
        error.getMessage());
  }

  /**
   * Rejects a resolved document whose lexicon id differs from the Extends reference only by
   * case, even when the resolver itself ignores case.
   */
  @Test
  void testExtendsReferenceIsComparedExactly() {
    final String extension = "<LexicalResource><LexiconExtension id=\"ext\" label=\"ext\" "
        + "language=\"de\" version=\"1\"><Extends ref=\"T-DE\" version=\"1\"/>"
        + "</LexiconExtension></LexicalResource>";
    final InvalidFormatException error = assertThrows(InvalidFormatException.class,
        () -> compose(extension, germanResolver()));
    assertEquals("Malformed WN-LMF document " + EXTENSION_NAME + ": Resolved resource "
        + GERMAN_BASE_NAME + " does not contain lexicon T-DE version 1", error.getMessage());
  }

  /**
   * Wraps extension content in a one-line document that extends the German base.
   *
   * @param content The extension content after its Extends element.
   * @return The document text.
   */
  private String germanExtension(String content) {
    return "<LexicalResource><LexiconExtension id=\"ext\" label=\"ext\" language=\"de\" "
        + "version=\"1\"><Extends ref=\"t-de\" version=\"1\"/>" + content
        + "</LexiconExtension></LexicalResource>";
  }

  /**
   * Builds a resolver that serves the scripts fixture for every reference; the reader selects
   * the lexicon with the exact id and version.
   *
   * @return The resolver.
   */
  private WnLmfResolver scriptsResolver() {
    return reference -> {
      final InputStream in = WnLmfExtensionScriptsTest.class.getResourceAsStream(SCRIPTS_FIXTURE);
      assertNotNull(in, "Fixture " + SCRIPTS_FIXTURE + " must be on the test classpath");
      return new WnLmfSource(SCRIPTS_FIXTURE, in);
    };
  }

  /**
   * Builds a resolver that serves the German base for every reference, whatever its case.
   *
   * @return The resolver.
   */
  private WnLmfResolver germanResolver() {
    return reference -> new WnLmfSource(GERMAN_BASE_NAME, utf8(GERMAN_BASE));
  }

  /**
   * Reads a one-lexicon document with a resolver.
   *
   * @param document The document text.
   * @param resolver The resolver for its base.
   * @return The composed knowledge base.
   * @throws IOException If reading or composition fails.
   */
  private LexicalKnowledgeBase compose(String document, WnLmfResolver resolver)
      throws IOException {
    return WnLmfReader.read(utf8(document), EXTENSION_NAME, resolver);
  }

  /**
   * Lists the ids of synsets in order.
   *
   * @param synsets The synsets.
   * @return Their ids.
   */
  private List<String> ids(List<Synset> synsets) {
    return synsets.stream().map(Synset::id).toList();
  }

  /**
   * Opens a document text as a UTF-8 stream.
   *
   * @param document The document text.
   * @return A stream over its UTF-8 bytes.
   */
  private InputStream utf8(String document) {
    return new ByteArrayInputStream(document.getBytes(StandardCharsets.UTF_8));
  }
}
