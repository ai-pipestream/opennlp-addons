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
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests dictionary TSV, passage JSON Lines, and vocabulary TSV interchange files.
 */
public class InterchangeFilesTest {

  private static Path fixture(String name, Path dir) throws IOException {
    final Path file = dir.resolve(name);
    try (InputStream in = InterchangeFilesTest.class
        .getResourceAsStream("/opennlp/embeddings/corpus/" + name)) {
      Files.copy(in, file, StandardCopyOption.REPLACE_EXISTING);
    }
    return file;
  }

  @Test
  void testDictionaryFixtureReads(@TempDir Path dir) throws Exception {
    final List<DictionaryEntry> entries =
        DictionaryEntry.readTsv(fixture("mini-dictionary.tsv", dir));
    assertEquals(12, entries.size());
    assertEquals("HABEAS CORPUS", entries.get(6).headword());
  }

  @Test
  void testDictionaryTsvRoundTrips(@TempDir Path dir) throws Exception {
    final List<DictionaryEntry> entries = List.of(
        new DictionaryEntry("A QUO", "from which; a fictional round-trip definition."),
        new DictionaryEntry("ZONE", "a fictional closing entry."));
    final Path file = dir.resolve("dictionary.tsv");
    DictionaryEntry.writeTsv(entries, file);
    assertEquals(entries, DictionaryEntry.readTsv(file));
  }

  @Test
  void testDictionaryWriterValidatesBeforeReplacingTheFile(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("dictionary.tsv");
    Files.writeString(file, "existing dictionary\n");
    final List<DictionaryEntry> entries = new ArrayList<>();
    entries.add(new DictionaryEntry("ALICE", "a named person in the example."));
    entries.add(null);

    assertThrows(IllegalArgumentException.class, () -> DictionaryEntry.writeTsv(entries, file));
    assertEquals("existing dictionary\n", Files.readString(file));
  }

  @Test
  void testDictionaryTsvRejectsMalformedLines(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("broken.tsv");
    final String message = "Line 2 of " + file + " must hold exactly one tab";
    Files.writeString(file, "A\tfirst entry text.\nNO TAB ON THIS LINE\n");
    assertEquals(message, assertThrows(InvalidFormatException.class,
        () -> DictionaryEntry.readTsv(file)).getMessage());
    Files.writeString(file, "A\tfirst entry text.\nTWO\tTABS\tHERE\n");
    assertEquals(message, assertThrows(InvalidFormatException.class,
        () -> DictionaryEntry.readTsv(file)).getMessage());
  }

  @Test
  void testDictionaryTsvRejectsBlankCellsAsInvalidFormat(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("blank-dictionary-cell.tsv");
    Files.writeString(file, "\tdefinition\n");
    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> DictionaryEntry.readTsv(file));
    assertEquals("Invalid dictionary entry on line 1 of " + file, e.getMessage());
    assertEquals("headword must not be blank", e.getCause().getMessage());
  }

  @Test
  void testDictionaryEntryValidation() {
    final String delimiter = "definition must not contain a tab, carriage return, or line feed";
    assertMessage("headword must not be null", () -> new DictionaryEntry(null, "x def"));
    assertMessage("headword must not be blank", () -> new DictionaryEntry(" ", "x def"));
    assertMessage("definition must not be null", () -> new DictionaryEntry("X", null));
    assertMessage(delimiter, () -> new DictionaryEntry("X", "a\tb"));
    assertMessage(delimiter, () -> new DictionaryEntry("X", "a\nb"));
    assertMessage(delimiter, () -> new DictionaryEntry("X", "a\rb"));
  }

  @Test
  void testPassageFixtureReads(@TempDir Path dir) throws Exception {
    final List<CasePassage> passages =
        CasePassage.readJsonl(fixture("mini-passages.jsonl", dir));
    assertEquals(6, passages.size());
    assertEquals("Alder v. Birch", passages.get(0).caseName());
    assertEquals("1 Fict. 1", passages.get(0).cite());
    assertTrue(passages.get(0).text().contains("habeas corpus"));
  }

  @Test
  void testPassageJsonlRoundTripsEscapes(@TempDir Path dir) throws Exception {
    final List<CasePassage> passages = List.of(new CasePassage(
        "9-0-0", "Quote \"v.\" Backslash\\Case", "9 Fict. 9", "1904-01-01", "9",
        "A text with a\ttab, a \"quote\", and a\nline break."));
    final Path file = dir.resolve("passages.jsonl");
    CasePassage.writeJsonl(passages, file);
    assertEquals(passages, CasePassage.readJsonl(file));
  }

  @Test
  void testPassageWriterValidatesBeforeReplacingTheFile(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("passages.jsonl");
    Files.writeString(file, "existing passages\n");
    final List<CasePassage> passages = new ArrayList<>();
    passages.add(new CasePassage("alice-0-0", "Alice v. Queen", "", "", "1",
        "Alice met the Queen in the garden."));
    passages.add(null);

    assertThrows(IllegalArgumentException.class, () -> CasePassage.writeJsonl(passages, file));
    assertEquals("existing passages\n", Files.readString(file));
  }

  @Test
  void testPassageJsonlRejectsMalformedLines(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("broken.jsonl");
    Files.writeString(file, "not json\n");
    assertThrows(InvalidFormatException.class, () -> CasePassage.readJsonl(file));
    Files.writeString(file, "[]\n");
    assertEquals("Expected a JSON object in " + file + " line 1", assertThrows(
        InvalidFormatException.class, () -> CasePassage.readJsonl(file)).getMessage());
    Files.writeString(file, "\n{\"id\": \"1\"}\n");
    assertEquals("Missing or non-string field 'case' in " + file + " line 2", assertThrows(
        InvalidFormatException.class, () -> CasePassage.readJsonl(file)).getMessage());
    Files.writeString(file, "{\"id\": 1}\n");
    assertEquals("Missing or non-string field 'id' in " + file + " line 1", assertThrows(
        InvalidFormatException.class, () -> CasePassage.readJsonl(file)).getMessage());
  }

  @Test
  void testPassageJsonlRejectsBlankRequiredFieldsAsInvalidFormat(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("blank-passage-field.jsonl");
    Files.writeString(file,
        "{\"id\": \" \", \"case\": \"Alder v. Birch\", \"cite\": \"1 Fict. 1\", "
            + "\"date\": \"1904-01-01\", \"vol\": \"1\", \"text\": \"Opinion text.\"}\n");
    assertThrows(InvalidFormatException.class, () -> CasePassage.readJsonl(file));
  }

  @Test
  void testVocabularyTsvRoundTrips(@TempDir Path dir) throws Exception {
    final List<TermCount> terms = List.of(
        new TermCount("habeas corpus", 12, true),
        new TermCount("unused headword", 0, true),
        new TermCount("court", 40, false));
    final Path file = dir.resolve("vocabulary.tsv");
    TermCount.writeTsv(terms, file);
    assertEquals(terms, TermCount.readTsv(file));
  }

  @Test
  void testVocabularyWriterValidatesBeforeReplacingTheFile(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("vocabulary.tsv");
    Files.writeString(file, "existing vocabulary\n");
    final List<TermCount> terms = new ArrayList<>();
    terms.add(new TermCount("alice", 3, false));
    terms.add(null);

    assertThrows(IllegalArgumentException.class, () -> TermCount.writeTsv(terms, file));
    assertEquals("existing vocabulary\n", Files.readString(file));
  }

  @Test
  void testVocabularyTsvRejectsMalformedLines(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("broken.tsv");
    Files.writeString(file, "term\tnot-a-number\tcorpus\n");
    assertEquals("Invalid count 'not-a-number' on line 1 of " + file, assertThrows(
        InvalidFormatException.class, () -> TermCount.readTsv(file)).getMessage());
    Files.writeString(file, "term\t3\tneither\n");
    assertEquals("Unknown source 'neither' on line 1 of " + file, assertThrows(
        InvalidFormatException.class, () -> TermCount.readTsv(file)).getMessage());
    Files.writeString(file, "term\t3\n");
    assertEquals("Line 1 of " + file + " must hold three tab-separated cells", assertThrows(
        InvalidFormatException.class, () -> TermCount.readTsv(file)).getMessage());
    Files.writeString(file, "term\t3\tcorpus\textra\n");
    assertEquals("Line 1 of " + file + " must hold three tab-separated cells", assertThrows(
        InvalidFormatException.class, () -> TermCount.readTsv(file)).getMessage());
  }

  /**
   * A count is a whole number in ASCII digits, as the writer produces it: a sign, digits of
   * another script, surrounding spaces, an exponent or a value beyond a long are malformed.
   */
  @ParameterizedTest
  @ValueSource(strings = {"+3", "-0", "-1", "\u0663", " 3", "3 ", "1e3", "99999999999999999999"})
  void testVocabularyCountsAreAsciiDigits(String count, @TempDir Path dir) throws IOException {
    final Path file = dir.resolve("vocabulary.tsv");
    Files.writeString(file, "term\t" + count + "\tcorpus\n");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> TermCount.readTsv(file));
    assertEquals("Invalid count '" + count + "' on line 1 of " + file, e.getMessage());
  }

  @Test
  void testVocabularyTsvRejectsBlankTermsAsInvalidFormat(@TempDir Path dir)
      throws IOException {
    final Path file = dir.resolve("blank-vocabulary-term.tsv");
    Files.writeString(file, "\t3\tcorpus\n");
    assertThrows(InvalidFormatException.class, () -> TermCount.readTsv(file));
  }

  @Test
  void testReadersRejectMalformedUtf8AsInvalidFormat(@TempDir Path dir) throws IOException {
    final Path file = dir.resolve("malformed-utf8");
    Files.write(file, new byte[] {(byte) 0xc3, 0x28, '\n'});

    assertThrows(InvalidFormatException.class, () -> DictionaryEntry.readTsv(file));
    assertThrows(InvalidFormatException.class, () -> CasePassage.readJsonl(file));
    assertThrows(InvalidFormatException.class, () -> TermCount.readTsv(file));
  }

  /**
   * A byte order mark that an editor writes at the start of a UTF-8 file is not part of the
   * first headword, term or JSON object.
   */
  @Test
  void testReadersSkipALeadingByteOrderMark(@TempDir Path dir) throws IOException {
    final Path dictionary = dir.resolve("dictionary.tsv");
    Files.writeString(dictionary, "﻿ABATEMENT\ta reduction of a claim.\n");
    assertEquals(List.of(new DictionaryEntry("ABATEMENT", "a reduction of a claim.")),
        DictionaryEntry.readTsv(dictionary));

    final Path vocabulary = dir.resolve("vocabulary.tsv");
    Files.writeString(vocabulary, "﻿abatement\t3\tdictionary\n");
    assertEquals(List.of(new TermCount("abatement", 3, true)), TermCount.readTsv(vocabulary));

    final Path passages = dir.resolve("passages.jsonl");
    Files.writeString(passages,
        "﻿{\"id\": \"1\", \"case\": \"Alder v. Birch\", \"cite\": \"1 Fict. 1\", "
            + "\"date\": \"1904-01-01\", \"vol\": \"1\", \"text\": \"Opinion text.\"}\n");
    assertEquals(List.of(new CasePassage("1", "Alder v. Birch", "1 Fict. 1", "1904-01-01", "1",
        "Opinion text.")), CasePassage.readJsonl(passages));
  }

  /** A U+FEFF after the first character is text, a zero width no-break space, and is kept. */
  @Test
  void testByteOrderMarkInsideAFileIsKept(@TempDir Path dir) throws IOException {
    final Path dictionary = dir.resolve("dictionary.tsv");
    Files.writeString(dictionary, "A\tfirst entry text.\n﻿B\tsecond entry text.\n");

    assertEquals("﻿B", DictionaryEntry.readTsv(dictionary).get(1).headword());
  }

  /**
   * A value made of Unicode whitespace only (no-break space, ideographic space, line separator)
   * is blank for the records, and a line made of it only is skipped by the readers, exactly as
   * an ASCII space is.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testUnicodeBlankValuesAreBlank(String blank, @TempDir Path dir) throws IOException {
    assertThrows(IllegalArgumentException.class, () -> new DictionaryEntry(blank, "x def"));
    assertThrows(IllegalArgumentException.class, () -> new DictionaryEntry("X", blank));
    assertThrows(IllegalArgumentException.class, () -> new TermCount(blank, 1, true));
    assertThrows(IllegalArgumentException.class,
        () -> new CasePassage(blank, "c", "", "", "1", "text"));
    assertThrows(IllegalArgumentException.class,
        () -> new CasePassage("1", "c", "", "", "1", blank));

    final Path dictionary = dir.resolve("dictionary.tsv");
    Files.writeString(dictionary, "X\tx def\n" + blank + "\n");
    assertEquals(1, DictionaryEntry.readTsv(dictionary).size());
    final Path vocabulary = dir.resolve("vocabulary.tsv");
    Files.writeString(vocabulary, "x\t3\tcorpus\n" + blank + "\n");
    assertEquals(1, TermCount.readTsv(vocabulary).size());
    final Path passages = dir.resolve("passages.jsonl");
    Files.writeString(passages,
        "{\"id\": \"1\", \"case\": \"Alder v. Birch\", \"cite\": \"1 Fict. 1\", "
            + "\"date\": \"1904-01-01\", \"vol\": \"1\", \"text\": \"Opinion text.\"}\n"
            + blank + "\n");
    assertEquals(1, CasePassage.readJsonl(passages).size());
  }

  /**
   * A TSV cell is written as UTF-8, which cannot encode an unpaired surrogate. The records
   * reject one, so the writers never replace a file and then fail halfway through it.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\uD800", "x\uDC00", "\uDC00\uD800"})
  void testTsvCellsRejectUnpairedSurrogates(String cell) {
    assertMessage("headword must not contain an unpaired surrogate",
        () -> new DictionaryEntry(cell, "x def"));
    assertMessage("definition must not contain an unpaired surrogate",
        () -> new DictionaryEntry("X", cell));
    assertMessage("term must not contain an unpaired surrogate",
        () -> new TermCount(cell, 1, true));
  }

  /** A supplementary character is a valid surrogate pair and round-trips through the TSV. */
  @Test
  void testTsvCellsKeepSupplementaryCharacters(@TempDir Path dir) throws IOException {
    final List<DictionaryEntry> entries =
        List.of(new DictionaryEntry("\uD801\uDC00", "a Deseret \uD83D\uDE00 definition."));
    final Path file = dir.resolve("dictionary.tsv");
    DictionaryEntry.writeTsv(entries, file);

    assertEquals(entries, DictionaryEntry.readTsv(file));
  }

  @Test
  void testTermCountValidation() {
    assertMessage("term must not be null", () -> new TermCount(null, 1, true));
    assertMessage("term must not be blank", () -> new TermCount(" ", 1, true));
    assertMessage("count must not be negative: -1", () -> new TermCount("x", -1, true));
    assertMessage("term must not contain a tab, carriage return, or line feed",
        () -> new TermCount("a\tb", 1, true));
  }

  @Test
  void testCasePassageValidation() {
    assertMessage("id must not be null", () -> new CasePassage(null, "c", "", "", "1", "text"));
    assertMessage("id must not be blank", () -> new CasePassage(" ", "c", "", "", "1", "text"));
    assertMessage("text must not be blank", () -> new CasePassage("1", "c", "", "", "1", " "));
    assertMessage("caseName must not be null",
        () -> new CasePassage("1", null, "", "", "1", "text"));
    assertMessage("volume must not be null",
        () -> new CasePassage("1", "c", "", "", null, "text"));
  }

  /**
   * Asserts that an action throws {@link IllegalArgumentException} with a message.
   *
   * @param message The expected message.
   * @param action  The action.
   */
  private static void assertMessage(String message, Executable action) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, action).getMessage());
  }
}
