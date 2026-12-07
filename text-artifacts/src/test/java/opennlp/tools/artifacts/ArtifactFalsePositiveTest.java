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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Checks ordinary multilingual text and punctuation for false positives. */
public class ArtifactFalsePositiveTest {

  private final CursorArtifactDetector detector = new CursorArtifactDetector();

  private static final String[] CLEAN_TEXT = {
      "OpenNLP 3.0 processes ordinary ASCII and version 3.0.0.",
      "Déjà vu à Paris, café, naïve, and João.",
      "Typography uses ‘quotes’, an ellipsis…, an euro sign €, and an en dash.",
      "Καλημέρα κόσμε",
      "Привет, мир",
      "東京で自然言語処理を試す",
      "مرحبا بالعالم",
      "हैलो दुनिया",
      "emoji 😀 and a family 👩‍👩‍👦 are ordinary text",
      "HTML tags like <script> and template braces {{value}} are visible text"
  };

  /**
   * Sentences in the typography of their languages, with no-break spaces before French
   * punctuation, German quotes after sharp s, and words in capitals that end in an
   * accented letter before a quote, dash, ellipsis or sign.
   */
  private static final String[] MULTILINGUAL_TEXT = {
      "« Voilà le résumé\u00A0», dit-elle. C’est l’été\u00A0: où est le café\u00A0?",
      "Il a répondu\u00A0: «\u00A0J’ai mangé\u00A0» puis «\u00A0déjà vu\u00A0» et «\u00A0voilà\u00A0».",
      "L’ÉTÉ\u00A0: CAFÉ\u00A0! RÉSUMÉ\u00A0» ÉLÈVE\u00A0–",
      "„Das ist groß“, sagte er. „Viel Spaß…“ – „Grüß Gott!“ Er weiß“",
      "Maße: 20\u00A0×\u00A030\u00A0cm, 3×½ Liter, 25\u00A0°C, Fuß–Weg, STRASSE",
      "¿Qué pasó? ¡Llegó el año nuevo! «Él dijo que sí». «LO ACABÓ»",
      "A irmã disse: “Não, amanhã.” São Paulo, coração, órgãos.",
      "Perché è già così? Più tardi, città, caffè. “CAFFÈ” PERÒ… CIÒ”",
      "La col·lecció d’il·lustracions és a l’església.",
      "Ærø, Øresund, Århus, Þórsmörk og Ísland. Smörgåsbord på svenska.",
      "Één coördinatie, ’s avonds, geïnteresseerd.",
      "Příliš žluťoučký kůň úpěl ďábelské ódy.",
      "Zażółć gęślą jaźń. Łódź, Kraków, Gdańsk.",
      "Árvíztűrő tükörfúrógép.",
      "Știința și învățământul în România.",
      "Pijamalı hasta yağız şoföre çabucak güvendi.",
      "Tiếng Việt: Hà Nội, Đà Nẵng, thành phố Hồ Chí Minh.",
      "Καλημέρα κόσμε· «Ελληνικά» – ΑΘΗΝΑ, Ωμέγα, π ≈ 3,14.",
      "Съешь же ещё этих мягких французских булок, да выпей чаю. «Москва»\u00A0– столица.",
      "Їжак, ґанок, «Київ».",
      "Đorđe, šećer, čaj; Žarko.",
      "Area 20\u00A0×\u00A030\u00A0cm², 25\u00A0°C, ±0.5\u00A0µm, ½ + ¼ = ¾.",
      "5\u00A0%, 1\u00A0000\u00A0€, £20, ¥500.",
      "© 2024 ACME™, ® ¶ § † ‡ • … ‰",
      "CAFÉ–BAR, CAFÉ…, “PERÚ”, JOSÉ’S, NESTLÉ®, «SÍ», ANDRÉ”",
      "He said “I like the ‘café’” and left.",
      "이 책은 좋다. שלום עולם. ภาษาไทย"
  };

  /** @return Clean fixtures, one per parameterized invocation. */
  private static List<String> cleanText() {
    return List.of(CLEAN_TEXT);
  }

  /** @return The clean and the multilingual fixtures. */
  private static List<String> allText() {
    final List<String> all = new ArrayList<>(List.of(CLEAN_TEXT));
    all.addAll(List.of(MULTILINGUAL_TEXT));
    return all;
  }

  /**
   * Each clean fixture remains unmatched in isolation.
   *
   * @param text The clean text to scan.
   */
  @ParameterizedTest
  @MethodSource("cleanText")
  void testCleanTextYieldsNothing(String text) {
    assertEquals(List.of(), detector.detect(text), text);
  }

  /** Joining the examples with punctuation produces no artifacts. */
  @Test
  void testJoinedCorpusYieldsNothing() {
    assertEquals(List.of(), detector.detect(String.join(" | ", CLEAN_TEXT)));
  }

  /**
   * Text in the typography of its language produces no artifacts, with or without the
   * mojibake sequence type.
   *
   * @param text The clean text to scan.
   */
  @ParameterizedTest
  @MethodSource("allText")
  void testMultilingualTextYieldsNothing(String text) {
    assertEquals(List.of(), detector.detect(text), text);
    assertEquals(List.of(), detector.withMojibakeSequences().detect(text), text);
  }

  /**
   * The same text read back through Windows-1252, with the ISO-8859-1 fallback for the
   * undefined bytes, is mojibake at every character that is not ASCII.
   *
   * @param text The clean text to damage.
   */
  @ParameterizedTest
  @MethodSource("allText")
  void testDamagedMultilingualTextIsMojibake(String text) {
    final byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
    final String decoded = new String(bytes, Charset.forName("windows-1252"));
    final StringBuilder damaged = new StringBuilder(bytes.length);
    for (int i = 0; i < bytes.length; i++) {
      damaged.append(decoded.charAt(i) == '\uFFFD' ? (char) (bytes[i] & 0xFF) : decoded.charAt(i));
    }
    final List<TextArtifact> found = detector.detect(damaged);
    for (int i = 0; i < damaged.length(); i++) {
      if (damaged.charAt(i) >= 0x80) {
        final int at = i;
        assertTrue(found.stream().anyMatch(artifact -> TextArtifact.TYPE_MOJIBAKE
            .equals(artifact.type()) && artifact.span().contains(at)),
            () -> "offset " + at + " of " + damaged + " in " + found);
      }
    }
  }

  /** Reports encoding damage and hidden tags in a positive control. */
  @Test
  void testControlTextStillFindsDamageAndHiddenTags() {
    final String hidden = new String(new int[] {0xE0073, 0xE0065, 0xE0063, 0xE007F}, 0, 4);
    final String damaged = new String(new int[] {0x00E2, 0x0082, 0x00AC}, 0, 3);

    assertEquals(2, detector.detect("price " + damaged + " " + hidden).size());
  }
}
