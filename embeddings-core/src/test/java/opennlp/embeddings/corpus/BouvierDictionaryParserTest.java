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

package opennlp.embeddings.corpus;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests Bouvier headwords, definitions, entities, and directory deduplication.
 */
public class BouvierDictionaryParserTest {

  private static String fixtureHtml;

  @BeforeAll
  static void loadFixture() throws IOException {
    try (InputStream in = BouvierDictionaryParserTest.class
        .getResourceAsStream("/opennlp/embeddings/corpus/mini-bouvier.htm")) {
      fixtureHtml = new String(in.readAllBytes(), StandardCharsets.UTF_8);
    }
  }

  @Test
  void testParsesEntriesAndFiltersFurniture() {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(fixtureHtml);

    // TEST ACT, TENANT, and T & E remain; the title paragraph and SHORT do not.
    assertEquals(3, entries.size());
    assertEquals("TEST ACT", entries.get(0).headword());
    assertTrue(entries.get(0).definition().startsWith("a fictional statute"));
    assertEquals("TENANT", entries.get(1).headword());
    assertEquals("T & E", entries.get(2).headword());
  }

  @Test
  void testContinuationParagraphExtendsThePreviousEntry() {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(fixtureHtml);
    assertTrue(entries.get(1).definition()
        .endsWith("2. The second clause of the tenant entry, appended as a continuation paragraph."));
  }

  @Test
  void testNonHeadwordBoldParagraphContinuesInsteadOfStartingAnEntry() {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(fixtureHtml);
    assertTrue(entries.get(2).definition()
        .endsWith("is not a headword, so this text continues the T & E entry."));
  }

  @Test
  void testDecodesNumericCharacterReferences() {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(
        "<p><b>DASH</b>, a &#150; b &#8212; c &#x2013; d, with padding to pass the filter.</p>");
    assertEquals(1, entries.size());
    // The C1 range maps through Windows-1252, so &#150; is an en dash.
    assertEquals("a \u2013 b \u2014 c \u2013 d, with padding to pass the filter.",
        entries.get(0).definition());
  }

  /**
   * Tag names, headwords and definitions are split, trimmed and collapsed on Unicode
   * White_Space: a no-break space, an ideographic space and a line separator behave like a space.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testWhitespaceHandlingIsUnicode(String space) {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(
        "<p" + space + "class=\"entry\"><b>" + space + "HEAD" + space + "</b>, a" + space + space
            + "definition long enough to pass the length filter here.</p>");
    assertEquals(1, entries.size());
    assertEquals("HEAD", entries.get(0).headword());
    assertEquals("a definition long enough to pass the length filter here.",
        entries.get(0).definition());
  }

  /**
   * Headwords and definitions are checked by code point: a capital letter outside the Basic
   * Multilingual Plane, here Deseret, is a headword letter, and a definition of 19 such letters
   * is 19 characters long, below the 20 the parser requires, though it takes 38 UTF-16 units.
   */
  @Test
  void testHeadwordsAndDefinitionLengthsCountCodePoints() {
    final String deseret = new String(Character.toChars(0x10400))
        + new String(Character.toChars(0x10401));
    final String shortDefinition = new String(Character.toChars(0x10428)).repeat(19);

    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(
        "<p><b>" + deseret + "</b>, a fictional definition long enough to pass the filter.</p>"
            + "<p><b>TERSE</b>, " + shortDefinition + "</p>");

    assertEquals(List.of(new DictionaryEntry(deseret,
        "a fictional definition long enough to pass the filter.")), entries);
  }

  @Test
  void testInvalidNumericCharacterReferenceRemainsLiteral() {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(
        "<p><b>BAD CODE</b>, a &#xD800; value in a fictional definition long enough to keep.</p>");
    assertEquals("a &#xD800; value in a fictional definition long enough to keep.",
        entries.get(0).definition());
  }

  /**
   * A numeric character reference takes ASCII digits only: a sign, or digits of another script
   * such as Arabic-Indic or fullwidth digits, leave the reference as literal text.
   */
  @ParameterizedTest
  @ValueSource(strings = {"&#+65;", "&#x+41;", "&#-65;", "&#\u0666\u0665;", "&#x\uFF14\uFF11;",
      "&#;", "&#x;", "&#xG1;"})
  void testNumericCharacterReferencesNeedAsciiDigits(String reference) {
    final List<DictionaryEntry> entries = BouvierDictionaryParser.parse(
        "<p><b>CODE</b>, a " + reference + " value in a fictional definition long enough.</p>");

    assertEquals("a " + reference + " value in a fictional definition long enough.",
        entries.get(0).definition());
  }

  @Test
  void testParseDirectoryDeduplicatesByFirstOccurrence(@TempDir Path dir) throws IOException {
    Files.writeString(dir.resolve("a.htm"),
        "<p><b>ALPHA</b>, the first file's definition of the alpha fixture entry.</p>");
    Files.writeString(dir.resolve("b.htm"),
        "<p><b>ALPHA</b>, the second file's definition, which first-wins must drop.</p>"
            + "<p><b>BETA</b>, the second file's beta entry with a long enough definition.</p>");

    final List<DictionaryEntry> entries = BouvierDictionaryParser.parseDirectory(dir);
    assertEquals(2, entries.size());
    assertEquals("ALPHA", entries.get(0).headword());
    assertTrue(entries.get(0).definition().startsWith("the first file's"));
    assertEquals("BETA", entries.get(1).headword());
  }

  /**
   * The archived pages are labelled ISO-8859-1, which HTML decodes as Windows-1252: a raw byte
   * 0x96 is an en dash and 0x93 and 0x94 are curly quotes, the same characters the numeric
   * references &amp;#150; and &amp;#147; give, not C1 control characters.
   */
  @Test
  void testParseDirectoryDecodesRawBytesAsWindows1252(@TempDir Path dir) throws IOException {
    Files.write(dir.resolve("bouvier_d.htm"), new byte[] {
        '<', 'p', '>', '<', 'b', '>', 'D', 'A', 'S', 'H', '<', '/', 'b', '>', ',', ' ',
        'a', ' ', (byte) 0x96, ' ', (byte) 0x93, 'b', (byte) 0x94, ' ', (byte) 0xE9, ' ',
        (byte) 0x81, ',', ' ', 'p', 'a', 'd', 'd', 'e', 'd', ' ', 'p', 'a', 's', 't', ' ',
        't', 'h', 'e', ' ', 'f', 'i', 'l', 't', 'e', 'r', '.', '<', '/', 'p', '>'});

    final List<DictionaryEntry> entries = BouvierDictionaryParser.parseDirectory(dir);

    // 0x81 is unassigned in Windows-1252; HTML keeps it as U+0081.
    assertEquals("a – “b” é \u0081, padded past the filter.",
        entries.get(0).definition());
  }

  /**
   * A page saved by a case-insensitive file system may carry the extension in any case. Other
   * extensions, a bare {@code .htm} name and a directory are not pages.
   */
  @ParameterizedTest
  @ValueSource(strings = {"bouvier_a.htm", "BOUVIER_A.HTM", "bouvier_a.Htm"})
  void testParseDirectoryMatchesTheExtensionWithoutCase(String fileName, @TempDir Path dir)
      throws IOException {
    Files.writeString(dir.resolve(fileName),
        "<p><b>ALPHA</b>, a fictional definition long enough to pass the filter.</p>");
    Files.writeString(dir.resolve("bouvier_b.html"),
        "<p><b>BETA</b>, a page with another extension that the directory scan skips.</p>");
    Files.writeString(dir.resolve(".htm"),
        "<p><b>GAMMA</b>, a hidden file with no name ahead of the extension, skipped.</p>");
    Files.createDirectory(dir.resolve("letters.htm"));

    final List<DictionaryEntry> entries = BouvierDictionaryParser.parseDirectory(dir);

    assertEquals(List.of("ALPHA"), entries.stream().map(DictionaryEntry::headword).toList());
  }

  @Test
  void testEmptyDirectoryIsRejected(@TempDir Path dir) {
    assertEquals("No .htm files in " + dir, assertThrows(InvalidFormatException.class,
        () -> BouvierDictionaryParser.parseDirectory(dir)).getMessage());
  }

  @Test
  void testNullArgumentsAreRejected() {
    assertEquals("html must not be null", assertThrows(IllegalArgumentException.class,
        () -> BouvierDictionaryParser.parse(null)).getMessage());
    assertEquals("directory must not be null", assertThrows(IllegalArgumentException.class,
        () -> BouvierDictionaryParser.parseDirectory(null)).getMessage());
  }
}
