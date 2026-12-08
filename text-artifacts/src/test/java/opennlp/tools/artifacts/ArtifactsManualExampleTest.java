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

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Runs the listings of the manual chapter {@code artifacts.xml}. The body of each method
 * is the listing of the section the method is named after, copied verbatim, so a change
 * here belongs in the chapter too.
 */
public class ArtifactsManualExampleTest {

  /** The listing of the section "Introduction". */
  @Test
  void testIntroduction() {
    ArtifactDetector detector = new CursorArtifactDetector();
    String text = "cafÃ© costs \uFFFD8";

    List<String> found = detector.detect(text).stream()
        .map(artifact -> artifact.type() + " " + artifact.span())
        .toList();

    assertEquals(List.of("mojibake [3..5)", "replacement [12..13)"), found);
  }

  /** The listing of the section "Selecting types". */
  @Test
  void testSelectingTypes() {
    ArtifactDetector textDamage = new CursorArtifactDetector(Set.of(
        TextArtifact.TYPE_MOJIBAKE,
        TextArtifact.TYPE_UNICODE_TAG));

    List<TextArtifact> damage = textDamage.detect("cafÃ© costs \uFFFD8");

    assertEquals(List.of(new TextArtifact(new Span(3, 5), TextArtifact.TYPE_MOJIBAKE)), damage);
    assertThrows(IllegalArgumentException.class,
        () -> new CursorArtifactDetector(Set.of("mojibak")));
  }

  /** The listing of the section "Character classes". */
  @Test
  void testCharacterClasses() {
    String text = "a\u0000\u001Bb\tc\uFDD0d\uE000e\u202Ef\uD800";

    List<String> found = new CursorArtifactDetector().detect(text).stream()
        .map(artifact -> artifact.type() + " " + artifact.span())
        .toList();

    assertEquals(List.of("control [1..3)", "noncharacter [6..7)", "private-use [8..9)",
        "bidi-control [10..11)", "unpaired-surrogate [12..13)"), found);
  }

  /** The listing of the section "Zero-width characters and variation selectors". */
  @Test
  void testZeroWidthCharacters() {
    ArtifactDetector detector = new CursorArtifactDetector();

    assertEquals(List.of(), detector.detect("Silben\u00ADtrennung"));
    assertEquals(List.of(), detector.detect("\u2764\uFE0F\u200D\uD83D\uDD25"));
    assertEquals(List.of(new TextArtifact(new Span(4, 6), TextArtifact.TYPE_ZERO_WIDTH)),
        detector.detect("pass\u200B\u200Bword"));
    assertEquals(List.of(new TextArtifact(new Span(2, 8), TextArtifact.TYPE_ZERO_WIDTH)),
        detector.detect("\uD83D\uDE00\uDB40\uDD01\uDB40\uDD02\uDB40\uDD03"));
  }

  /** The listing of the section "Unicode tags". */
  @Test
  void testUnicodeTags() {
    String flag = "\uD83C\uDFF4";
    String england = flag + "\uDB40\uDC67\uDB40\uDC62\uDB40\uDC65\uDB40\uDC6E\uDB40\uDC67\uDB40\uDC7F";
    String hidden = "ok\uDB40\uDC68\uDB40\uDC69";

    ArtifactDetector detector = new CursorArtifactDetector();

    assertEquals(List.of(), detector.detect(england));
    assertEquals(List.of(new TextArtifact(new Span(2, 6), TextArtifact.TYPE_UNICODE_TAG)),
        detector.detect(hidden));
  }

  /** The listing of the section "Mojibake". */
  @Test
  void testMojibake() {
    ArtifactDetector detector = new CursorArtifactDetector();

    assertEquals(List.of(new TextArtifact(new Span(3, 6), TextArtifact.TYPE_MOJIBAKE)),
        detector.detect("donâ€™t"));
    assertEquals(List.of(), detector.detect("déjà vu"));
    assertEquals(List.of(), detector.detect("JOSÉ” and café\u00A0»"));
    assertEquals(List.of(new TextArtifact(new Span(3, 5), TextArtifact.TYPE_MOJIBAKE)),
        detector.detect("TÄMÄ”"));
  }

  /** The listing of the section "Mojibake sequences". */
  @Test
  void testMojibakeSequences() {
    CursorArtifactDetector detector = new CursorArtifactDetector().withMojibakeSequences();
    String sequence = TextArtifact.TYPE_MOJIBAKE_SEQUENCE;

    assertEquals(List.of(), new CursorArtifactDetector().detect("cafÃ©…"));
    assertEquals(List.of(new TextArtifact(new Span(3, 5), sequence)),
        detector.detect("cafÃ©…"));
    assertEquals(List.of(new TextArtifact(new Span(3, 5), sequence)),
        detector.detect("caf√©"));
    assertEquals(List.of(new TextArtifact(new Span(4, 7), sequence)),
        detector.detect("say â€\uFFFDhi"));
  }

  /** The listing of the section "Repeated lines". */
  @Test
  void testRepeatedLines() {
    CursorArtifactDetector detector = new CursorArtifactDetector().withRepeatedLines(3);
    String text = "ACME Report\nPage 1 of 3\nIntro\nACME Report\nPage 2 of 3\nBody\n"
        + "ACME Report\nPage 3 of  3\nEnd";

    List<String> lines = detector.detect(text).stream()
        .map(artifact -> artifact.span().getCoveredText(text).toString())
        .toList();

    assertEquals(List.of("ACME Report", "Page 1 of 3", "ACME Report", "Page 2 of 3",
        "ACME Report", "Page 3 of  3"), lines);
  }

  /** The listing of the section "Overlapping findings". */
  @Test
  void testOverlappingFindings() {
    CursorArtifactDetector detector = new CursorArtifactDetector().withRepeatedLines(2);
    String text = "Total Â\u0080\u0000\nTotal Â\u0080\u0000";

    List<String> found = detector.detect(text).stream()
        .map(artifact -> artifact.type() + " " + artifact.span())
        .toList();

    assertEquals(List.of("repeated-line [0..6)", "mojibake [6..8)", "control [8..9)",
        "repeated-line [10..16)", "mojibake [16..18)", "control [18..19)"), found);
  }

  /** The listing of the section "The artifacts layer". */
  @Test
  void testArtifactsLayer() {
    Document document = new ArtifactAnnotator()
        .annotate(Document.of("cafÃ© costs \uFFFD8"));

    List<Annotation<TextArtifact>> artifacts = document.get(ArtifactAnnotator.ARTIFACTS);

    assertEquals(2, artifacts.size());
    assertEquals("Ã©", artifacts.get(0).span().getCoveredText(document.text()).toString());
    assertEquals(TextArtifact.TYPE_MOJIBAKE, artifacts.get(0).value().type());
  }

  /** The listing of the section "Masking findings". */
  @Test
  void testMaskingFindings() {
    String text = "cafÃ© costs \uFFFD8";
    Document document = new ArtifactAnnotator().annotate(Document.of(text));

    StringBuilder masked = new StringBuilder(text);
    for (Annotation<TextArtifact> artifact : document.get(ArtifactAnnotator.ARTIFACTS)) {
      for (int i = artifact.span().getStart(); i < artifact.span().getEnd(); i++) {
        masked.setCharAt(i, '#');
      }
    }

    assertEquals("caf## costs #8", masked.toString());
  }

  /** The listing of the section "Custom detectors". */
  @Test
  void testCustomDetectors() {
    ArtifactDetector tabs = text -> {
      List<TextArtifact> found = new ArrayList<>();
      for (int i = 0; i < text.length(); i++) {
        if (text.charAt(i) == '\t') {
          found.add(new TextArtifact(new Span(i, i + 1), "tab"));
        }
      }
      return found;
    };

    Document document = new ArtifactAnnotator(tabs).annotate(Document.of("a\tb"));

    assertEquals(List.of(new Annotation<>(new Span(1, 2), new TextArtifact(new Span(1, 2), "tab"))),
        document.get(ArtifactAnnotator.ARTIFACTS));
  }
}
