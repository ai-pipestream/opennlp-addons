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

package opennlp.tools.artifacts;

import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;

/** Tests the mojibake sequence and repeated line types, which are off by default. */
class ArtifactOptionalTypesTest {

  private static final CursorArtifactDetector DEFAULT = new CursorArtifactDetector();
  private static final CursorArtifactDetector SEQUENCES = DEFAULT.withMojibakeSequences();
  private static final CursorArtifactDetector SEQUENCES_ONLY =
      new CursorArtifactDetector(Set.of(TextArtifact.TYPE_MOJIBAKE_SEQUENCE));

  private static TextArtifact artifact(int start, int end, String type) {
    return new TextArtifact(new Span(start, end), type);
  }

  private static List<String> covered(String text, List<TextArtifact> found) {
    final List<String> parts = new ArrayList<>();
    for (final TextArtifact artifact : found) {
      parts.add(artifact.span().getCoveredText(text) + "|" + artifact.type());
    }
    return parts;
  }

  @Test
  void testSequencesAreOffByDefault() {
    Assertions.assertEquals(List.of(), DEFAULT.detect("caf\u00C3\u00A9\u2026"));
  }

  @Test
  void testSequenceNextToAGenuineCharacter() {
    // The typed ellipsis is byte 0x85 in Windows-1252, a bare continuation after the
    // image of U+00E9, so the run does not decode as a whole.
    final String text = "caf\u00C3\u00A9\u2026 and na\u00C3\u00AF\u2014ve";

    Assertions.assertEquals(List.of(), DEFAULT.detect(text));
    Assertions.assertEquals(List.of("\u00C3\u00A9|mojibake-sequence",
        "\u00C3\u00AF|mojibake-sequence"), covered(text, SEQUENCES.detect(text)));
  }

  @Test
  void testSequenceWithAByteLostToAReplacementCharacter() {
    // U+00C1 is C3 81 in UTF-8, and Windows-1252 leaves 0x81 undefined.
    final String text = "\u00C3\uFFFDLVAREZ";

    Assertions.assertEquals(List.of(artifact(1, 2, TextArtifact.TYPE_REPLACEMENT)),
        DEFAULT.detect(text));
    Assertions.assertEquals(List.of(artifact(0, 2, TextArtifact.TYPE_MOJIBAKE_SEQUENCE)),
        SEQUENCES.detect(text));
  }

  @Test
  void testDamagedJapaneseIsOneSequenceRun() {
    final String text = new String("\u3053\u3093\u306B\u3061\u306F".getBytes(StandardCharsets.UTF_8),
        Charset.forName("windows-1252"));

    Assertions.assertTrue(text.indexOf('\uFFFD') >= 0);
    Assertions.assertTrue(DEFAULT.detect(text).stream()
        .allMatch(found -> TextArtifact.TYPE_REPLACEMENT.equals(found.type())));
    Assertions.assertEquals(List.of(artifact(0, text.length(),
        TextArtifact.TYPE_MOJIBAKE_SEQUENCE)), SEQUENCES.detect(text));
  }

  @ParameterizedTest
  @ValueSource(strings = {"caf\u221A\u00A9|\u221A\u00A9", "don\u201A\u00C4\u00F4t|\u201A\u00C4\u00F4"})
  void testMacRomanSequences(String example) {
    final int bar = example.indexOf('|');
    final String text = example.substring(0, bar);

    Assertions.assertEquals(List.of(), DEFAULT.detect(text));
    Assertions.assertEquals(List.of(example.substring(bar + 1) + "|mojibake-sequence"),
        covered(text, SEQUENCES.detect(text)));
  }

  @Test
  void testRoundTripMojibakeTakesPrecedenceOverSequences() {
    final String text = "caf\u00C3\u00A9 \u00E2\u20AC\u2122";

    Assertions.assertEquals(DEFAULT.detect(text), SEQUENCES.detect(text));
    Assertions.assertEquals(List.of(artifact(3, 5, TextArtifact.TYPE_MOJIBAKE),
        artifact(6, 9, TextArtifact.TYPE_MOJIBAKE)), SEQUENCES.detect(text));
  }

  @ParameterizedTest
  @ValueSource(strings = {
      "\u201C\u00E9lan\u201D and \u00AB\u00E9t\u00E9\u00BB",
      "CAF\u00C9 \u2013 BAR, \u2014\u00E0 bient\u00F4t\u2026",
      "\u2018\u00E0\u2019 \u2026\u00E0",
      "S\u00C3O PAULO, \u00C5NGSTR\u00D6M, \u00C9COLE",
      "Stra\u00DFe \u2022 Gr\u00FC\u00DFe \u2122 \u00A9 2024",
      "na\u00EFve caf\u00E9 \u00FCber se\u00F1or \u00C6sir",
      "\u041F\u0440\u0438\u0432\u0435\u0442 \u03B1\u03B2\u03B3 \u4E2D\u6587",
  })
  void testGenuineTextHasNoSequences(String text) {
    Assertions.assertEquals(List.of(), SEQUENCES.detect(text), text);
  }

  @Test
  void testAccentedCapitalBeforeADashIsNotMojibake() {
    // C9 96 is the UTF-8 of U+0256: the run is valid UTF-8 by coincidence.
    final String text = "CAF\u00C9\u2013BAR";

    Assertions.assertEquals(List.of(), DEFAULT.detect(text));
    Assertions.assertEquals(List.of(), SEQUENCES_ONLY.detect(text));
  }

  @Test
  void testSingleSequenceAfterAWordNeedsAMojibakeCharacter() {
    // E9 A0 BB is the UTF-8 of U+983B, a CJK ideograph glued to a Latin word.
    final String french = "caf\u00E9\u00A0\u00BB";

    Assertions.assertEquals(List.of(), SEQUENCES_ONLY.detect(french));
    Assertions.assertEquals(List.of(artifact(0, 3, TextArtifact.TYPE_MOJIBAKE_SEQUENCE)),
        SEQUENCES_ONLY.detect("\u00E9\u00A0\u00BB"));
    Assertions.assertEquals(List.of(artifact(3, 6, TextArtifact.TYPE_MOJIBAKE_SEQUENCE)),
        SEQUENCES_ONLY.detect("don\u00E2\u20AC\u2122t"));
  }

  @Test
  void testSequencesOfSeveralCharactersNeedNoMojibakeCharacter() {
    // Two images in a row count even when each alone would not: U+983B twice.
    final String text = "x\u00E9\u00A0\u00BB\u00E9\u00A0\u00BB\u2026";

    Assertions.assertEquals(List.of(artifact(1, 7, TextArtifact.TYPE_MOJIBAKE_SEQUENCE)),
        SEQUENCES_ONLY.detect(text));
  }

  @Test
  void testALostByteIsOneOfTheUndefinedBytes() {
    // C2 81, C2 8D, C2 8F, C2 90 and C2 9D decode to C1 controls, no target character.
    Assertions.assertEquals(List.of(), SEQUENCES_ONLY.detect("\u00C2\uFFFD"));
    // After E0 the second byte must be A0 or above, which no undefined byte is.
    Assertions.assertEquals(List.of(), SEQUENCES_ONLY.detect("\u00E0\uFFFD\u00BB"));
    // E2 80 9D is the right double quotation mark.
    Assertions.assertEquals(List.of(artifact(0, 3, TextArtifact.TYPE_MOJIBAKE_SEQUENCE)),
        SEQUENCES_ONLY.detect("\u00E2\u20AC\uFFFD"));
  }

  @Test
  void testSequencesTakePrecedenceOverClasses() {
    // U+0081 is a control and the image of the continuation byte of U+00C1.
    final String text = "\u00C3\u0081\u2026";

    Assertions.assertEquals(List.of(artifact(1, 2, TextArtifact.TYPE_CONTROL)),
        DEFAULT.detect(text));
    Assertions.assertEquals(List.of(artifact(0, 2, TextArtifact.TYPE_MOJIBAKE_SEQUENCE)),
        SEQUENCES.detect(text));
  }

  @Test
  void testSequenceDoesNotDecodeOverlongOrSurrogateForms() {
    // E0 80 80 is overlong and ED A0 80 encodes a surrogate.
    for (final String text : List.of("\u00E0\u20AC\u20AC", "\u00ED\u00A0\u20AC")) {
      Assertions.assertEquals(List.of(), SEQUENCES.detect(text), text);
    }
  }

  private static String report(int pages) {
    final StringBuilder text = new StringBuilder();
    for (int page = 1; page <= pages; page++) {
      text.append("ACME Corporation  Annual Report 2024\n");
      text.append("Body text of page ").append(page).append(", which differs: ")
          .append("x".repeat(page)).append(".\n");
      text.append(page).append('\n');
      text.append("   Page ").append(page).append(" of ").append(pages).append("\r\n\n");
    }
    return text.toString();
  }

  private static List<String> lines(String text, List<TextArtifact> found) {
    final List<String> lines = new ArrayList<>();
    for (final TextArtifact artifact : found) {
      Assertions.assertEquals(TextArtifact.TYPE_REPEATED_LINE, artifact.type());
      lines.add(artifact.span().getCoveredText(text).toString());
    }
    return lines;
  }

  @Test
  void testRepeatedLinesAreOffByDefault() {
    Assertions.assertEquals(List.of(), DEFAULT.detect(report(4)));
  }

  @Test
  void testHeadersAndPageLabelsRepeat() {
    final String text = report(3);

    Assertions.assertEquals(List.of(
        "ACME Corporation  Annual Report 2024", "Page 1 of 3",
        "ACME Corporation  Annual Report 2024", "Page 2 of 3",
        "ACME Corporation  Annual Report 2024", "Page 3 of 3"),
        lines(text, DEFAULT.withRepeatedLines(3).detect(text)));
    Assertions.assertEquals(DEFAULT.withRepeatedLines(3).detect(text),
        new CursorArtifactDetector(Set.of(TextArtifact.TYPE_REPEATED_LINE)).detect(text));
  }

  @Test
  void testTwoOccurrencesAreNotEnoughByDefault() {
    Assertions.assertEquals(List.of(), DEFAULT.withRepeatedLines(3).detect(report(2)));
    Assertions.assertEquals(4, DEFAULT.withRepeatedLines(2).detect(report(2)).size());
  }

  @Test
  void testInnerWhitespaceAndDigitRunsAreFolded() {
    final String text = "Page 1 of 9\nPage\u00A0 22 of 9\nPage\t\u0663\u0663 of 10\nPage one of nine\n";

    Assertions.assertEquals(List.of("Page 1 of 9", "Page\u00A0 22 of 9", "Page\t\u0663\u0663 of 10"),
        lines(text, DEFAULT.withRepeatedLines(3).detect(text)));
  }

  @Test
  void testLinesWithoutLettersAreNotCompared() {
    Assertions.assertEquals(List.of(),
        DEFAULT.withRepeatedLines(3).detect("12.5\n13.7\n8.2\n- 4 -\n- 5 -\n- 6 -\n"));
  }

  @Test
  void testEscapedDigitMarkerDoesNotJoinDifferentLines() {
    final String text = "a\u0000x\na1x\na\u0000x\na2x\na\u0000x\n";

    Assertions.assertEquals(List.of(), lines(text, new CursorArtifactDetector(
        Set.of(TextArtifact.TYPE_REPEATED_LINE)).withRepeatedLines(4).detect(text)));
  }

  @Test
  void testCharacterFindingsInsideARepeatedLineKeepTheirSpans() {
    final String text = "Confidential\u0000Draft\r\nConfidential\u0000Draft\u2028Confidential\u0000Draft";

    final List<TextArtifact> found = DEFAULT.withRepeatedLines(3).detect(text);

    Assertions.assertEquals(List.of(artifact(0, 12, TextArtifact.TYPE_REPEATED_LINE),
        artifact(12, 13, TextArtifact.TYPE_CONTROL),
        artifact(13, 18, TextArtifact.TYPE_REPEATED_LINE)), found.subList(0, 3));
    Assertions.assertEquals(9, found.size());
  }

  @Test
  void testRejectsInvalidRepeatedLineMinimum() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> DEFAULT.withRepeatedLines(1));
    Assertions.assertThrows(IllegalArgumentException.class, () -> DEFAULT.withRepeatedLines(0));
  }

  @Test
  void testFindingsAreOrderedAndDisjointOnGeneratedText() {
    final int[] pool = {'a', 'Q', ' ', '.', '\n', '\r', '1', 0xFFFD, 0x0000, 0x0081, 0xFDD0,
        0xE000, 0x202E, 0x200B, 0x200D, 0xE0067, 0x1F3F4, 0x1F600, 0xFE0F, 0x0301, 0x0663,
        0x00C3, 0x00C2, 0x00E2, 0x00F0, 0x00A9, 0x00AF, 0x0080, 0x20AC, 0x2122, 0x221A,
        0x201A, 0x00C4, 0x2026, 0x2028};
    final CursorArtifactDetector all = SEQUENCES.withRepeatedLines(2);
    long state = 0x9E3779B97F4A7C15L;
    for (int round = 0; round < 2000; round++) {
      final StringBuilder text = new StringBuilder();
      final int length = (int) Math.floorMod(state, 40L);
      for (int i = 0; i < length; i++) {
        state ^= state << 13;
        state ^= state >>> 7;
        state ^= state << 17;
        text.appendCodePoint(pool[(int) Math.floorMod(state, (long) pool.length)]);
      }
      state ^= state << 13;
      state ^= state >>> 7;
      state ^= state << 17;
      int previousEnd = 0;
      for (final TextArtifact artifact : all.detect(text)) {
        final Span span = artifact.span();
        Assertions.assertTrue(previousEnd <= span.getStart() && span.getStart() < span.getEnd()
            && span.getEnd() <= text.length(), () -> "bad span " + span + " in " + text);
        previousEnd = span.getEnd();
      }
    }
  }
}
