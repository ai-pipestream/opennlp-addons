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

package opennlp.tools.formats.glossary;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.glossary.GlossaryEntry;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.WhitespaceMode;

/** Tests TBX versions, language selection, entity handling, and entry validation. */
public class TbxGlossaryReaderTest {

  /**
   * Loads English terms and aliases from TBX 2 with an external DTD declaration.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testReadsV2TermEntriesForLanguage() throws IOException {
    final TbxGlossaryReader reader = new TbxGlossaryReader("en");
    final List<GlossaryEntry> entries;
    try (InputStream in = getClass().getResourceAsStream("glossary-v2.tbx")) {
      entries = reader.read(in);
    }

    Assertions.assertEquals(3, entries.size());
    Assertions.assertEquals("c1", entries.get(0).id());
    Assertions.assertEquals("hot dog", entries.get(0).term());
    Assertions.assertEquals("c1", entries.get(1).id());
    Assertions.assertEquals("frankfurter", entries.get(1).term());
    Assertions.assertEquals("c2", entries.get(2).id());
    Assertions.assertEquals("New York City", entries.get(2).term());
  }

  /**
   * Selects German terms from a multilingual file.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testReadsOtherLanguageFromSameFile() throws IOException {
    final TbxGlossaryReader reader = new TbxGlossaryReader("de");
    final List<GlossaryEntry> entries;
    try (InputStream in = getClass().getResourceAsStream("glossary-v2.tbx")) {
      entries = reader.read(in);
    }

    Assertions.assertEquals(1, entries.size());
    Assertions.assertEquals("c1", entries.get(0).id());
    Assertions.assertEquals("Wiener W\u00FCrstchen", entries.get(0).term());
  }

  /**
   * Loads terms and aliases from TBX 3 elements in the ISO 30042 namespace.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testReadsV3ConceptEntries() throws IOException {
    final TbxGlossaryReader reader = new TbxGlossaryReader("en");
    final List<GlossaryEntry> entries;
    try (InputStream in = getClass().getResourceAsStream("glossary-v3.tbx")) {
      entries = reader.read(in);
    }

    Assertions.assertEquals(3, entries.size());
    Assertions.assertEquals("ML", entries.get(0).id());
    Assertions.assertEquals("machine learning", entries.get(0).term());
    Assertions.assertEquals("NN", entries.get(1).id());
    Assertions.assertEquals("neural network", entries.get(1).term());
    Assertions.assertEquals("NN", entries.get(2).id());
    Assertions.assertEquals("neural net", entries.get(2).term());
  }

  /**
   * Matches language tags without case sensitivity and distinguishes regional subtags.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testLanguageMatchingIsCaseInsensitiveAndPrefixBased() throws IOException {
    try (InputStream in = getClass().getResourceAsStream("glossary-v2.tbx")) {
      Assertions.assertEquals(3, new TbxGlossaryReader("EN-us").read(in).size());
    }
    try (InputStream in = getClass().getResourceAsStream("glossary-v2.tbx")) {
      Assertions.assertTrue(new TbxGlossaryReader("en-GB").read(in).isEmpty());
    }
  }

  /**
   * Returns no entries when the requested language is not present.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testAbsentLanguageYieldsEmptyList() throws IOException {
    final TbxGlossaryReader reader = new TbxGlossaryReader("sv");
    try (InputStream in = getClass().getResourceAsStream("glossary-v2.tbx")) {
      Assertions.assertTrue(reader.read(in).isEmpty());
    }
  }

  /**
   * Detects the input encoding from a byte order mark or the encoding declaration.
   *
   * @param charset The encoding of the document bytes.
   * @param declaration The XML declaration, possibly empty.
   * @throws IOException If reading fails.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "UTF-8|", "UTF-8|<?xml version='1.0' encoding='UTF-8'?>",
      "UTF-16|", "UTF-16LE|<?xml version='1.0' encoding='UTF-16LE'?>",
      "ISO-8859-1|<?xml version='1.0' encoding='ISO-8859-1'?>"
  })
  void testDetectsDocumentEncoding(String charset, String declaration) throws IOException {
    final String doc = (declaration == null ? "" : declaration)
        + "<martif><text><body><termEntry id=\"c1\"><langSet xml:lang=\"de\">"
        + "<tig><term>Wiener W\u00FCrstchen</term></tig></langSet></termEntry>"
        + "</body></text></martif>";

    Assertions.assertEquals(List.of(new GlossaryEntry("c1", "Wiener W\u00FCrstchen")),
        new TbxGlossaryReader("de").read(
            new ByteArrayInputStream(doc.getBytes(Charset.forName(charset)))));
  }

  /**
   * Keeps supplementary characters and combining marks of a term intact.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testSupplementaryAndCombiningCharactersSurvive() throws IOException {
    final String term = "\uD835\uDD07ecaf\u00E9 \u4E2D\u6587 cafe\u0301";
    final String doc = "<martif><text><body><termEntry id=\"c1\"><langSet xml:lang=\"en\">"
        + "<tig><term>" + term + "</term></tig></langSet></termEntry></body></text></martif>";

    Assertions.assertEquals(List.of(new GlossaryEntry("c1", term)), new TbxGlossaryReader("en")
        .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8))));
  }

  /**
   * Expands internal entity references in terms.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testInternalDtdEntityResolves() throws IOException {
    final String doc = "<?xml version=\"1.0\"?>"
        + "<!DOCTYPE martif [<!ENTITY co \"Acme Corp\">]>"
        + "<martif type=\"TBX\"><text><body>"
        + "<termEntry id=\"c1\"><langSet xml:lang=\"en\">"
        + "<tig><term>&co; press</term></tig>"
        + "</langSet></termEntry>"
        + "</body></text></martif>";

    final List<GlossaryEntry> entries = new TbxGlossaryReader("en")
        .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8)));

    Assertions.assertEquals(1, entries.size());
    Assertions.assertEquals("Acme Corp press", entries.get(0).term());
  }

  /** Rejects an external entity in a term. */
  @Test
  void testExternalEntityFailsClosed() {
    final String doc = "<?xml version=\"1.0\"?>"
        + "<!DOCTYPE martif [<!ENTITY xxe SYSTEM \"file:///nonexistent-entity\">]>"
        + "<martif type=\"TBX\"><text><body>"
        + "<termEntry id=\"c1\"><langSet xml:lang=\"en\">"
        + "<tig><term>&xxe;</term></tig>"
        + "</langSet></termEntry>"
        + "</body></text></martif>";

    final InvalidFormatException ex = Assertions.assertThrows(InvalidFormatException.class,
        () -> new TbxGlossaryReader("en")
            .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8))));
    Assertions.assertEquals("external entity declarations are not supported: xxe"
        + " on line 1, column 89", ex.getMessage());
  }

  /** Rejects a term entry without an identifier, naming the entry's location. */
  @Test
  void testMissingEntryIdFailsLoud() {
    final String doc = "<?xml version=\"1.0\"?>"
        + "<martif type=\"TBX\"><text><body>"
        + "<termEntry><langSet xml:lang=\"en\">"
        + "<tig><term>orphan</term></tig>"
        + "</langSet></termEntry>"
        + "</body></text></martif>";

    final InvalidFormatException ex = Assertions.assertThrows(InvalidFormatException.class,
        () -> new TbxGlossaryReader("en")
            .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8))));
    Assertions.assertEquals("term entry must have a nonblank id attribute on line 1, column 64",
        ex.getMessage());
  }

  /**
   * Strips Unicode whitespace such as no-break and ideographic spaces around a term.
   *
   * @throws IOException If reading fails.
   */
  @Test
  void testTermIsTrimmedOfUnicodeWhitespace() throws IOException {
    final String doc = "<?xml version=\"1.0\"?>"
        + "<martif type=\"TBX\"><text><body>"
        + "<termEntry id=\"c1\"><langSet xml:lang=\"en\">"
        + "<tig><term>\u00A0hot dog\u3000</term></tig>"
        + "</langSet></termEntry>"
        + "</body></text></martif>";

    final List<GlossaryEntry> entries = new TbxGlossaryReader("en")
        .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8)));
    Assertions.assertEquals(1, entries.size());
    Assertions.assertEquals("hot dog", entries.get(0).term());
  }

  /** Rejects a blank term in a selected language, naming the term's location. */
  @Test
  void testBlankTermFailsLoud() {
    final String doc = "<?xml version=\"1.0\"?>"
        + "<martif type=\"TBX\"><text><body>\n"
        + "<termEntry id=\"c1\"><langSet xml:lang=\"en\">\n"
        + "<tig><term>   </term></tig>"
        + "</langSet></termEntry>"
        + "</body></text></martif>";

    final InvalidFormatException ex = Assertions.assertThrows(InvalidFormatException.class,
        () -> new TbxGlossaryReader("en")
            .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8))));
    Assertions.assertEquals("blank term in entry \"c1\" on line 3, column 12", ex.getMessage());
  }

  /**
   * The blank checks follow the Unicode White_Space property whatever the active
   * {@link WhitespaceMode}: U+0085 (next line) is not whitespace under the legacy
   * definition, but a language tag, an entry id or a term made of it is still blank.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testBlankChecksIgnoreTheWhitespaceMode() {
    final String prefix = "<?xml version=\"1.0\"?><martif type=\"TBX\"><text><body>";
    final String suffix = "</body></text></martif>";
    final String blankId = prefix + "<termEntry id=\"\u0085\"><langSet xml:lang=\"en\">"
        + "<tig><term>hot dog</term></tig></langSet></termEntry>" + suffix;
    final String blankTerm = prefix + "<termEntry id=\"c1\"><langSet xml:lang=\"en\">"
        + "<tig><term>\u0085</term></tig></langSet></termEntry>" + suffix;
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      Assertions.assertEquals("languageTag must not be null or blank", Assertions.assertThrows(
          IllegalArgumentException.class, () -> new TbxGlossaryReader("\u0085")).getMessage());
      Assertions.assertEquals("term entry must have a nonblank id attribute on line 1, column 71",
          Assertions.assertThrows(InvalidFormatException.class, () -> new TbxGlossaryReader("en")
              .read(new ByteArrayInputStream(blankId.getBytes(StandardCharsets.UTF_8))))
              .getMessage());
      Assertions.assertEquals("blank term in entry \"c1\" on line 1, column 106",
          Assertions.assertThrows(InvalidFormatException.class, () -> new TbxGlossaryReader("en")
              .read(new ByteArrayInputStream(blankTerm.getBytes(StandardCharsets.UTF_8))))
              .getMessage());
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  /** Reports truncated XML as invalid content. */
  @Test
  void testMalformedXmlFailsAsInvalidFormat() {
    final String doc = "<?xml version=\"1.0\"?><martif type=\"TBX\"><text><body>"
        + "<termEntry id=\"c1\"><langSet xml:lang=\"en\"><tig><term>cut off";

    final InvalidFormatException ex = Assertions.assertThrows(InvalidFormatException.class,
        () -> new TbxGlossaryReader("en")
            .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8))));
    Assertions.assertEquals("malformed TBX content on line 1, column 113: XML document structures must"
        + " start and end within the same entity.", ex.getMessage());
  }

  /** Rejects an unsupported root element. */
  @Test
  void testWrongRootElementFailsLoud() {
    final String doc = "<?xml version=\"1.0\"?><html><body><p>not a termbase</p></body></html>";

    final InvalidFormatException ex = Assertions.assertThrows(InvalidFormatException.class,
        () -> new TbxGlossaryReader("en")
            .read(new ByteArrayInputStream(doc.getBytes(StandardCharsets.UTF_8))));
    Assertions.assertEquals(
        "expected a TBX martif or tbx root element, found: html on line 1, column 28",
        ex.getMessage());
  }

  /**
   * Rejects a missing or blank language tag.
   *
   * @param languageTag The invalid tag.
   */
  @ParameterizedTest
  @NullAndEmptySource
  @ValueSource(strings = {" ", "\u3000"})
  void testInvalidLanguageTag(String languageTag) {
    final IllegalArgumentException ex = Assertions.assertThrows(IllegalArgumentException.class,
        () -> new TbxGlossaryReader(languageTag));
    Assertions.assertEquals("languageTag must not be null or blank", ex.getMessage());
  }

  /** Rejects a null input stream. */
  @Test
  void testNullInput() {
    final TbxGlossaryReader reader = new TbxGlossaryReader("en");
    final IllegalArgumentException ex = Assertions.assertThrows(IllegalArgumentException.class,
        () -> reader.read(null));
    Assertions.assertEquals("in must not be null", ex.getMessage());
  }
}
