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
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.embeddings.JsonText;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies the CAP volume reader against zips authored in the test: case metadata
 * extraction, official-citation selection, paragraph packing, and the
 * malformed-content contract.
 */
public class CapVolumeReaderTest {

  /**
   * Writes a volume zip with one {@code json/NNNN-01.json} entry per case.
   *
   * @param dir   The directory to write into.
   * @param name  The zip file name.
   * @param cases The case JSON objects.
   * @return The zip file.
   * @throws IOException Thrown if writing fails.
   */
  static Path zip(Path dir, String name, String... cases) throws IOException {
    final Path file = dir.resolve(name);
    try (ZipOutputStream out = new ZipOutputStream(Files.newOutputStream(file))) {
      for (int i = 0; i < cases.length; i++) {
        out.putNextEntry(new ZipEntry(String.format("json/%04d-01.json", i + 1)));
        out.write(cases[i].getBytes(StandardCharsets.UTF_8));
        out.closeEntry();
      }
    }
    return file;
  }

  /**
   * {@return a case JSON object in the CAP shape}
   *
   * @param id        The case id.
   * @param name      The abbreviated case name.
   * @param citations The citations JSON array.
   * @param opinions  The opinion texts.
   */
  static String caseJson(long id, String name, String citations, String... opinions) {
    final StringBuilder ops = new StringBuilder();
    for (String opinion : opinions) {
      if (ops.length() > 0) {
        ops.append(',');
      }
      final StringBuilder text = new StringBuilder();
      text.append(JsonText.quote(opinion));
      ops.append("{\"type\": \"majority\", \"text\": ").append(text).append('}');
    }
    return "{\"id\": " + id + ", \"name_abbreviation\": \"" + name + "\", "
        + "\"decision_date\": \"1906-01-02\", \"citations\": " + citations + ", "
        + "\"casebody\": {\"opinions\": [" + ops + "]}}";
  }

  @Test
  void testReadsCasesWithOfficialCites(@TempDir Path dir) throws Exception {
    final Path volume = zip(dir, "200.zip",
        caseJson(11, "Alder v. Birch",
            "[{\"type\": \"parallel\", \"cite\": \"26 S. Ct. 1\"},"
                + " {\"type\": \"official\", \"cite\": \"200 U.S. 1\"}]",
            "First paragraph of the only opinion.\nSecond paragraph of it."),
        caseJson(12, "Crown v. Dole",
            "[{\"type\": \"parallel\", \"cite\": \"26 S. Ct. 9\"}]",
            "An opinion in a case without an official citation."));

    final List<CasePassage> passages = CapVolumeReader.read(volume);
    assertEquals(2, passages.size());
    assertEquals("11-0-0", passages.get(0).id());
    assertEquals("Alder v. Birch", passages.get(0).caseName());
    assertEquals("200 U.S. 1", passages.get(0).cite());
    assertEquals("200", passages.get(0).volume());
    assertEquals("First paragraph of the only opinion. Second paragraph of it.",
        passages.get(0).text());
    // Without an official citation the first citation stands in.
    assertEquals("26 S. Ct. 9", passages.get(1).cite());
  }

  @Test
  void testPacksParagraphsToTheSoftTarget() {
    // About 500 characters.
    final String paragraph = StringUtil.trimUnicodeWhitespace("word ".repeat(100));
    final List<String> passages =
        CapVolumeReader.passagesOf(paragraph + "\n" + paragraph + "\n" + paragraph);
    // Two paragraphs fit under the 1200-char target; the third opens a new passage.
    assertEquals(2, passages.size());
    assertTrue(passages.get(0).length() > CapVolumeReader.TARGET_CHARS / 2);
  }

  @Test
  void testCutsAnOverlongParagraphAtASpaceBeforeTheHardMaximum() {
    // About 3000 characters without a line break.
    final String paragraph = StringUtil.trimUnicodeWhitespace("word ".repeat(600));
    final List<String> passages = CapVolumeReader.passagesOf(paragraph);
    assertEquals(2, passages.size());
    assertTrue(passages.get(0).length() < CapVolumeReader.HARD_MAX_CHARS);
    assertTrue(passages.get(0).endsWith("word"));
  }

  /**
   * Paragraph trimming, blank-paragraph skipping and the soft cut all follow the Unicode
   * White_Space property: a no-break space, an ideographic space and a line separator count.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testParagraphsAreTrimmedAndCutAtUnicodeWhitespace(String space) {
    assertTrue(CapVolumeReader.passagesOf(space + "\n" + space + space).isEmpty());
    assertEquals(List.of("word"), CapVolumeReader.passagesOf(space + "word" + space));

    final String paragraph = ("word" + space).repeat(600);
    final List<String> passages = CapVolumeReader.passagesOf(paragraph);
    assertEquals(2, passages.size());
    assertTrue(passages.get(0).length() < CapVolumeReader.HARD_MAX_CHARS);
    assertTrue(passages.get(0).endsWith("word"));
    assertTrue(passages.get(1).startsWith("word"));
    assertTrue(passages.get(1).endsWith("word"));
  }

  @Test
  void testCutsAnOverlongParagraphAtUnicodeWhitespace() {
    // Em spaces only: the cut must still fall between words, not at the hard maximum.
    final String paragraph = StringUtil.trimUnicodeWhitespace("word\u2003".repeat(600));
    final List<String> passages = CapVolumeReader.passagesOf(paragraph);
    assertEquals(2, passages.size());
    assertTrue(passages.get(0).length() < CapVolumeReader.HARD_MAX_CHARS);
    assertTrue(passages.get(0).endsWith("word"));
    assertTrue(passages.get(1).startsWith("word"));
  }

  @Test
  void testHardCutBoundIsExclusive() {
    // A space exactly at the hard maximum must not be chosen as the cut.
    final String paragraph =
        "x".repeat(CapVolumeReader.HARD_MAX_CHARS) + " tail of the fixture paragraph";
    final List<String> passages = CapVolumeReader.passagesOf(paragraph);
    assertEquals(CapVolumeReader.HARD_MAX_CHARS, passages.get(0).length());
    assertEquals("tail of the fixture paragraph", passages.get(1));
  }

  @Test
  void testHardCutKeepsSurrogatePairsTogether() {
    // One leading char shifts every pair so the hard maximum falls between a high and a low
    // surrogate; the cut must move so neither passage holds half a character.
    final String paragraph = "x" + "\uD83D\uDE00".repeat(CapVolumeReader.HARD_MAX_CHARS);
    final List<String> passages = CapVolumeReader.passagesOf(paragraph);
    for (String passage : passages) {
      assertFalse(Character.isHighSurrogate(passage.charAt(passage.length() - 1)));
      assertFalse(Character.isLowSurrogate(passage.charAt(0)));
      assertTrue(passage.length() <= CapVolumeReader.HARD_MAX_CHARS);
    }
    assertEquals(paragraph, String.join("", passages));
  }

  @Test
  void testMalformedCaseJsonIsRejected(@TempDir Path dir) throws IOException {
    final Path volume = zip(dir, "7.zip", "{\"id\": 1}");
    assertMalformed("Missing casebody.opinions in " + volume + "!json/0001-01.json", volume);
  }

  @Test
  void testMalformedUtf8IsRejected(@TempDir Path dir) throws IOException {
    final Path volume = dir.resolve("8.zip");
    try (ZipOutputStream out = new ZipOutputStream(Files.newOutputStream(volume))) {
      out.putNextEntry(new ZipEntry("json/0001-01.json"));
      out.write(("{\"id\": 1, \"name_abbreviation\": \"Alder v. Birch\", "
          + "\"decision_date\": \"1906-01-02\", \"citations\": [], "
          + "\"casebody\": {\"opinions\": [{\"text\": \"Opinion ")
          .getBytes(StandardCharsets.UTF_8));
      out.write(new byte[] {(byte) 0xc3, 0x28});
      out.write(" text.\"}]}}".getBytes(StandardCharsets.UTF_8));
      out.closeEntry();
    }

    assertMalformed("Invalid UTF-8 in " + volume + "!json/0001-01.json", volume);
  }

  @Test
  void testZipWithoutCaseEntriesIsRejected(@TempDir Path dir) throws IOException {
    final Path volume = dir.resolve("9.zip");
    try (ZipOutputStream out = new ZipOutputStream(Files.newOutputStream(volume))) {
      out.putNextEntry(new ZipEntry("README.txt"));
      out.write("No case entries.".getBytes(StandardCharsets.UTF_8));
      out.closeEntry();
    }

    assertMalformed("No json/*.json case entries in " + volume, volume);
  }

  @Test
  void testNonScalarCaseIdIsRejected(@TempDir Path dir) throws IOException {
    final String json = caseJson(1, "Alder v. Birch", "[]", "Opinion text.")
        .replace("\"id\": 1", "\"id\": true");
    final Path volume = zip(dir, "10.zip", json);

    assertMalformed("Missing or invalid case id in " + volume + "!json/0001-01.json", volume);
  }

  @Test
  void testNullZipIsRejected() {
    assertEquals("zip must not be null",
        assertThrows(IllegalArgumentException.class, () -> CapVolumeReader.read(null))
            .getMessage());
  }

  @Test
  void testPathWithoutAFileNameIsRejected(@TempDir Path dir) {
    final Path root = dir.getRoot();
    assertEquals("zip must name a file: " + root, assertThrows(IllegalArgumentException.class,
        () -> CapVolumeReader.read(root)).getMessage());
  }

  @ParameterizedTest
  @ValueSource(strings = {"201.zip", "201.ZIP", "201.Zip"})
  void testZipExtensionIsMatchedWithoutCase(String fileName, @TempDir Path dir)
      throws Exception {
    assertTrue(CapVolumeReader.isVolumeZip(fileName));
    final Path volume = zip(dir, fileName,
        caseJson(21, "Elm v. Fir", "[{\"type\": \"official\", \"cite\": \"201 U.S. 1\"}]",
            "One paragraph."));
    assertEquals("201", CapVolumeReader.read(volume).get(0).volume());
  }

  @ParameterizedTest
  @ValueSource(strings = {"201", "201.json", "201.zip.txt", ".zip"})
  void testOtherNamesAreNotVolumeZips(String fileName) {
    assertFalse(CapVolumeReader.isVolumeZip(fileName));
  }

  /**
   * Asserts that reading a volume fails with an {@link InvalidFormatException} and a message.
   *
   * @param message The expected message.
   * @param volume  The volume zip.
   */
  private static void assertMalformed(String message, Path volume) {
    assertEquals(message, assertThrows(InvalidFormatException.class,
        () -> CapVolumeReader.read(volume)).getMessage());
  }
}
