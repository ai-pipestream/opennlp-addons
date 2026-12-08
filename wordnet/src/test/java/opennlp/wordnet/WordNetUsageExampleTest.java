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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.tools.wordnet.WordNetRelation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Runs the examples from the WordNet manual chapter against the test fixtures. */
public class WordNetUsageExampleTest {

  /**
   * Load, lookup, and Morphy lemmatize as the chapter shows.
   */
  @Test
  void testLoadLookupAndLemmatize() throws IOException {
    final LexicalKnowledgeBase lexicon = WnLmfReaderTest.fixture();
    final List<Synset> senses = lexicon.lookup("dog", WordNetPOS.NOUN);
    assertEquals(1, senses.size());
    assertEquals("mini-n1", senses.get(0).id());
    assertEquals(List.of("dog", "domestic dog"), senses.get(0).lemmas());
    assertEquals("a domesticated canid", senses.get(0).gloss());
    assertEquals("mini-n1", lexicon.lookup("Domestic_Dog", WordNetPOS.NOUN).get(0).id());

    final MorphyLemmatizer lemmatizer = new MorphyLemmatizer(lexicon,
        MorphyExceptions.load(WndbReaderTest.fixtureDirectory()));
    assertEquals("mouse",
        lemmatizer.lemmatize(new String[] {"mice"}, new String[] {"NNS"})[0]);
    assertEquals("dog",
        lemmatizer.lemmatize(new String[] {"dogs"}, new String[] {"NNS"})[0]);
  }

  /**
   * Loads through the Path entry points shown in the manual:
   * {@code WnLmfReader.read(Path)} on a file named {@code en-wordnet.xml} (a temp-dir copy of
   * the fixture) and {@code WndbReader.read(Path)} on a WNDB {@code dict} directory.
   */
  @Test
  void testLoadFromPath(@TempDir Path tempDir) throws IOException {
    final Path file = tempDir.resolve("en-wordnet.xml");
    try (InputStream in = WnLmfReaderTest.class.getResourceAsStream("mini-wn-lmf.xml")) {
      assertNotNull(in, "Fixture mini-wn-lmf.xml must be on the test classpath");
      Files.copy(in, file);
    }
    final LexicalKnowledgeBase lexicon = WnLmfReader.read(file);
    assertEquals("mini-n1", lexicon.lookup("dog", WordNetPOS.NOUN).get(0).id());

    final LexicalKnowledgeBase wndbLexicon = WndbReader.read(WndbReaderTest.fixtureDirectory());
    assertEquals(List.of("dog", "domestic dog"),
        wndbLexicon.lookup("dog", WordNetPOS.NOUN).get(0).lemmas());
  }

  /** Load and select one language from a multi-lexicon resource as the chapter shows. */
  @Test
  void testLoadMultilingualResource() throws IOException {
    try (InputStream in = WordNetUsageExampleTest.class
        .getResourceAsStream("omw-multilingual.xml")) {
      assertNotNull(in, "Fixture omw-multilingual.xml must be on the test classpath");
      final WnLmfResource resource = WnLmfReader.readResource(in, "omw-multilingual.xml");
      final WnLmfLexicon spanish = resource.lexicon("omw-es").orElseThrow();

      assertEquals("es", spanish.language());
      final WnLmfDependency englishBase = spanish.dependencies().get(0);
      assertEquals("omw-en", englishBase.ref());
      assertEquals("2.0", englishBase.version());
      assertEquals("omw-es-02084071-n",
          spanish.knowledgeBase().lookup("perro", WordNetPOS.NOUN).get(0).id());
    }
  }

  /**
   * Runs the manual's file-based extension example and checks the base remains unchanged.
   *
   * @param directory The directory for the example documents.
   * @throws IOException If a document cannot be copied or read.
   */
  @Test
  void testComposeLexiconExtension(@TempDir Path directory) throws IOException {
    for (final String fixture : List.of("extension-base.xml", "extension-computer-science.xml")) {
      try (InputStream input = WordNetUsageExampleTest.class.getResourceAsStream(fixture)) {
        assertNotNull(input, fixture);
        Files.copy(input, directory.resolve(fixture));
      }
    }
    final WnLmfResolver resolver = reference -> {
      if ("ewn".equals(reference.ref()) && "2020".equals(reference.version())) {
        return new WnLmfSource("extension-base.xml",
            Files.newInputStream(directory.resolve("extension-base.xml")));
      }
      throw new IOException("No lexicon " + reference.ref() + " " + reference.version());
    };
    final WnLmfResource resource = WnLmfReader.readResource(
        directory.resolve("extension-computer-science.xml"), resolver);
    final WnLmfLexicon composed = resource.lexicons().get(0);

    final WnLmfDependency base = composed.extensionOf().orElseThrow();
    assertEquals("ewn", base.ref());
    assertEquals("2020", base.version());
    assertEquals("omw-fr", composed.dependencies().get(0).ref());

    final LexicalKnowledgeBase lexicon = composed.knowledgeBase();
    final List<Synset> senses = lexicon.lookup("process", WordNetPOS.NOUN);
    assertEquals(3, senses.size());
    final Synset added = senses.get(2);
    assertEquals("ewn-20000123-n", added.id());
    assertEquals("a running instance of a computer program", added.gloss());

    final String hypernymId = added.related(WordNetRelation.HYPERNYM).get(0);
    assertEquals(List.of("software"), lexicon.synset(hypernymId).orElseThrow().lemmas());
    assertEquals(2, WnLmfReader.read(directory.resolve("extension-base.xml"))
        .lookup("process", WordNetPOS.NOUN).size());
  }

  /**
   * Lemmatize a sentence through the list form with Universal Dependencies tags, as the
   * chapter's Morphy listing shows; a token with no lemma yields the unknown marker.
   */
  @Test
  void testLemmatizeListForm() throws IOException {
    final MorphyLemmatizer lemmatizer = new MorphyLemmatizer(WnLmfReaderTest.fixture(),
        MorphyExceptions.load(WndbReaderTest.fixtureDirectory()));
    assertEquals(List.of(List.of("run"), List.of("walk"), List.of("man"), List.of("O")),
        lemmatizer.lemmatize(List.of("running", "walked", "men", "flew"),
            List.of("VERB", "VERB", "NOUN", "VERB")));
  }

  /**
   * Look up lemmas in Russian, Hindi and Japanese from one resource as the chapter's script
   * listing shows: capitals, a decomposed nukta and a supplementary-plane kanji all match.
   */
  @Test
  void testLookupInOtherScripts() throws IOException {
    try (InputStream in = WordNetUsageExampleTest.class
        .getResourceAsStream("unicode-wn-lmf.xml")) {
      assertNotNull(in, "Fixture unicode-wn-lmf.xml must be on the test classpath");
      final WnLmfResource resource = WnLmfReader.readResource(in, "unicode-wn-lmf.xml");
      final LexicalKnowledgeBase russian = resource.lexicon("t-ru").orElseThrow().knowledgeBase();
      final LexicalKnowledgeBase hindi = resource.lexicon("t-hi").orElseThrow().knowledgeBase();
      final LexicalKnowledgeBase japanese = resource.lexicon("t-ja").orElseThrow().knowledgeBase();

      assertEquals("t-ru-dog",
          russian.lookup("\u0421\u041e\u0411\u0410\u041a\u0410", WordNetPOS.NOUN).get(0).id());
      final Synset pen = hindi.lookup("\u0915\u093c\u0932\u092e", WordNetPOS.NOUN).get(0);
      assertEquals("t-hi-pen", pen.id());
      assertEquals(List.of("\u0958\u0932\u092e"), pen.lemmas());
      assertEquals("t-ja-hokke", japanese.lookup("\ud867\ude3d", WordNetPOS.NOUN).get(0).id());
    }
  }

  /**
   * Catch the format error for a sense whose synset is not declared, as the chapter's
   * malformed input listing shows.
   */
  @Test
  void testReportMalformedInput() {
    final String document = """
        <LexicalResource>
          <Lexicon id="ex" label="Example" language="en" version="1">
            <LexicalEntry id="ex-cat-n">
              <Lemma writtenForm="cat" partOfSpeech="n"/>
              <Sense id="ex-cat-n-1" synset="ex-feline"/>
            </LexicalEntry>
          </Lexicon>
        </LexicalResource>
        """;
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> WnLmfReader.read(
            new ByteArrayInputStream(document.getBytes(StandardCharsets.UTF_8)), "cats.xml"));
    assertEquals("Malformed WN-LMF document cats.xml at line 5: Sense ex-cat-n-1 references "
        + "undeclared synset ex-feline", e.getMessage());
  }

  /**
   * Follow the hypernym relation from the first sense of dog as the chapter's relation
   * navigation listing shows.
   */
  @Test
  void testNavigateRelations() {
    final LexicalKnowledgeBase lexicon = WnLmfReaderTest.fixture();
    final Synset dog = lexicon.lookup("dog", WordNetPOS.NOUN).get(0);
    final List<String> parents = dog.related(WordNetRelation.HYPERNYM);
    assertEquals(List.of("mini-n2"), parents);

    final Synset parent = lexicon.synset(parents.get(0)).orElseThrow();
    assertEquals(List.of("canid"), parent.lemmas());
    assertEquals("a carnivorous mammal with nonretractile claws", parent.gloss());

    assertEquals(List.of("mini-n1"), lexicon.related("mini-n2", WordNetRelation.HYPONYM));
  }

  /** Navigate WN-LMF semantic-role relations as the extended relation example shows. */
  @Test
  void testNavigateSemanticRoleRelations() throws IOException {
    try (InputStream in = WordNetUsageExampleTest.class
        .getResourceAsStream("relation-usage-wn-lmf.xml")) {
      assertNotNull(in, "Fixture relation-usage-wn-lmf.xml must be on the test classpath");
      final LexicalKnowledgeBase lexicon =
          WnLmfReader.read(in, "relation-usage-wn-lmf.xml");
      final Synset purchase = lexicon.lookup("purchase", WordNetPOS.VERB).get(0);

      final String agentId = purchase.related(WordNetRelation.INVOLVED_AGENT).get(0);
      final String instrumentId = purchase.related(WordNetRelation.INVOLVED_INSTRUMENT).get(0);
      assertEquals(List.of("buyer"), lexicon.synset(agentId).orElseThrow().lemmas());
      assertEquals(List.of("payment card"),
          lexicon.synset(instrumentId).orElseThrow().lemmas());
    }
  }
}
