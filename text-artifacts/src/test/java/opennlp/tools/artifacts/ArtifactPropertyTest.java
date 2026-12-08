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

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Checks the detector on generated text against rules written out separately: the
 * class of each code point, the zero-width set, the tag block and the UTF-8 decoding of
 * a mojibake run. The generator is seeded, so a failure repeats on the next run.
 */
class ArtifactPropertyTest {

  private static final Charset WINDOWS_1252 = Charset.forName("windows-1252");

  /** The types the per-code-point scan reports. */
  private static final List<String> CLASS_TYPES = List.of(TextArtifact.TYPE_REPLACEMENT,
      TextArtifact.TYPE_CONTROL, TextArtifact.TYPE_NONCHARACTER,
      TextArtifact.TYPE_UNPAIRED_SURROGATE, TextArtifact.TYPE_PRIVATE_USE,
      TextArtifact.TYPE_BIDI_CONTROL);

  /** Code points of every class and of every context the rules look at. */
  private static final int[] POOL = {
      'a', 'b', 'z', 'Q', ' ', '.', '\n', '\t', '\r', '1', 0x0B, 0x0C, 0x2028, 0x0663,
      0xFFFD, 0x0000, 0x001B, 0x007F, 0x0085, 0x009F, 0x001C,
      0xFDD0, 0xFFFE, 0x1FFFF, 0x10FFFF,
      0xE000, 0xF8FF, 0xF0000, 0x100000,
      0x202E, 0x2068, 0x200E, 0x061C,
      0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD, 0x180E,
      0xFE0F, 0xFE0E, 0xE0100, 0x180B,
      0xE0067, 0xE0062, 0xE0065, 0xE006E, 0xE007F, 0xE0031, 0x1F3F4,
      0x1F600, 0x2764, 0x0301, 0x0E01, 0x0628, 0x10400,
      0xD800, 0xDC00,
      0x00C3, 0x00C2, 0x00E2, 0x00F0, 0x00A9, 0x00AF, 0x0080, 0x20AC, 0x2122, 0x0098,
      0x2026, 0x221A, 0x201A, 0x00C4, 0x00F4, 0x00E9, 0x00C9, 0x201D, 0x00A0, 0x00BB,
      0x0081, 0x008D};

  /** A xorshift64* generator. */
  private static final class Rng {
    private long state;

    Rng(long seed) {
      state = seed;
    }

    long next() {
      state ^= state >>> 12;
      state ^= state << 25;
      state ^= state >>> 27;
      return state * 0x2545F4914F6CDD1DL;
    }

    int below(int bound) {
      return (int) Long.remainderUnsigned(next(), bound);
    }
  }

  private static String generate(Rng rng) {
    final StringBuilder text = new StringBuilder();
    final int length = rng.below(40);
    for (int i = 0; i < length; i++) {
      text.appendCodePoint(POOL[rng.below(POOL.length)]);
    }
    return text.toString();
  }

  /**
   * Classifies a code point of a text read by code points, where a surrogate code
   * point is always unpaired.
   *
   * @param c The code point.
   * @return The class type, or {@code null}.
   */
  private static String referenceClass(int c) {
    if (c >= 0xD800 && c <= 0xDFFF) {
      return TextArtifact.TYPE_UNPAIRED_SURROGATE;
    }
    if (c == 0xFFFD) {
      return TextArtifact.TYPE_REPLACEMENT;
    }
    if ((c >= 0x09 && c <= 0x0D) || c == 0x85) {
      return null;
    }
    if (c <= 0x1F || (c >= 0x7F && c <= 0x9F)) {
      return TextArtifact.TYPE_CONTROL;
    }
    if ((c >= 0xFDD0 && c <= 0xFDEF) || (c & 0xFFFF) >= 0xFFFE) {
      return TextArtifact.TYPE_NONCHARACTER;
    }
    if ((c >= 0xE000 && c <= 0xF8FF) || (c >= 0xF0000 && c <= 0x10FFFD)) {
      return TextArtifact.TYPE_PRIVATE_USE;
    }
    if ((c >= 0x202A && c <= 0x202E) || (c >= 0x2066 && c <= 0x2069) || c == 0x200E
        || c == 0x200F || c == 0x061C) {
      return TextArtifact.TYPE_BIDI_CONTROL;
    }
    return null;
  }

  private static boolean isReferenceZeroWidth(int c) {
    return c == 0xAD || c == 0x180E || (c >= 0x200B && c <= 0x200D)
        || (c >= 0x2060 && c <= 0x2064) || c == 0xFEFF || (c >= 0x180B && c <= 0x180D)
        || c == 0x180F || (c >= 0xFE00 && c <= 0xFE0F) || (c >= 0xE0100 && c <= 0xE01EF);
  }

  private static boolean isLineBreak(int c) {
    return c == '\n' || c == 0x0B || c == 0x0C || c == '\r' || c == 0x85 || c == 0x2028
        || c == 0x2029;
  }

  /**
   * Tests whether the Windows-1252 bytes of a text, with the ISO-8859-1 bytes for the
   * characters at or below U+00FF, are UTF-8 that is not ASCII.
   *
   * @param s The text.
   * @return {@code true} if the bytes decode.
   */
  private static boolean roundTrips(CharSequence s) {
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    for (int i = 0; i < s.length(); i++) {
      final char c = s.charAt(i);
      if (c <= 0xFF) {
        bytes.write(c);
      } else {
        final byte[] encoded = String.valueOf(c).getBytes(WINDOWS_1252);
        if (encoded.length != 1 || encoded[0] == '?') {
          return false;
        }
        bytes.write(encoded[0]);
      }
    }
    try {
      final String decoded = StandardCharsets.UTF_8.newDecoder()
          .onMalformedInput(CodingErrorAction.REPORT)
          .onUnmappableCharacter(CodingErrorAction.REPORT)
          .decode(ByteBuffer.wrap(bytes.toByteArray())).toString();
      return decoded.chars().anyMatch(c -> c >= 0x80);
    } catch (CharacterCodingException e) {
      return false;
    }
  }

  /**
   * Checks that findings are ordered, disjoint, non-empty, inside the text and do not
   * split a surrogate pair, and that the annotator puts them in the layer unchanged.
   */
  private static void checkStructure(String text, List<TextArtifact> found,
      ArtifactDetector detector) {
    int previousEnd = 0;
    for (final TextArtifact artifact : found) {
      final Span span = artifact.span();
      assertTrue(previousEnd <= span.getStart() && span.getStart() < span.getEnd()
          && span.getEnd() <= text.length(), () -> "bad span " + span + " in " + found);
      assertTrue(!splitsPair(text, span.getStart()) && !splitsPair(text, span.getEnd()),
          () -> "split pair " + span + " in " + found);
      previousEnd = span.getEnd();
    }
    final List<TextArtifact> layer = new ArrayList<>();
    for (final Annotation<TextArtifact> annotation : new ArtifactAnnotator(detector)
        .annotate(Document.of(text)).get(ArtifactAnnotator.ARTIFACTS)) {
      assertEquals(annotation.span(), annotation.value().span());
      layer.add(annotation.value());
    }
    assertEquals(found, layer);
  }

  private static boolean splitsPair(String text, int at) {
    return at > 0 && at < text.length() && Character.isHighSurrogate(text.charAt(at - 1))
        && Character.isLowSurrogate(text.charAt(at));
  }

  private static String covering(List<TextArtifact> found, int at) {
    for (final TextArtifact artifact : found) {
      if (artifact.span().contains(at)) {
        return artifact.type();
      }
    }
    return null;
  }

  private static List<TextArtifact> ofType(List<TextArtifact> found, String type) {
    return found.stream().filter(artifact -> artifact.type().equals(type)).toList();
  }

  /**
   * Each default finding covers only code points of its type, every classified code point
   * is reported as its class or inside mojibake, and a class run ends where its class
   * ends unless mojibake follows.
   */
  @Test
  void testGeneratedTextMatchesTheReferenceClasses() {
    final Rng rng = new Rng(0x9E3779B97F4A7C15L);
    final CursorArtifactDetector detector = new CursorArtifactDetector();
    for (int round = 0; round < 4000; round++) {
      final String text = generate(rng);
      final List<TextArtifact> found = detector.detect(text);
      checkStructure(text, found, detector);
      for (final TextArtifact artifact : found) {
        final String covered = artifact.span().getCoveredText(text).toString();
        final String type = artifact.type();
        final boolean matches = switch (type) {
          case TextArtifact.TYPE_ZERO_WIDTH ->
              covered.codePoints().allMatch(ArtifactPropertyTest::isReferenceZeroWidth);
          case TextArtifact.TYPE_UNICODE_TAG ->
              covered.codePoints().allMatch(c -> c >= 0xE0000 && c <= 0xE007F);
          case TextArtifact.TYPE_MOJIBAKE -> roundTrips(covered);
          default -> CLASS_TYPES.contains(type)
              && covered.codePoints().allMatch(c -> type.equals(referenceClass(c)));
        };
        assertTrue(matches, () -> type + " " + artifact.span() + " in " + escape(text));
      }
      for (int i = 0; i < text.length(); ) {
        final int c = text.codePointAt(i);
        final String type = referenceClass(c);
        final String cover = covering(found, i);
        if (type != null && !type.equals(cover) && !TextArtifact.TYPE_MOJIBAKE.equals(cover)) {
          fail(type + " at " + i + " is " + cover + " in " + escape(text));
        }
        i += Character.charCount(c);
      }
      for (final TextArtifact artifact : found) {
        final int end = artifact.span().getEnd();
        if (CLASS_TYPES.contains(artifact.type()) && end < text.length()
            && artifact.type().equals(referenceClass(text.codePointAt(end)))) {
          assertEquals(TextArtifact.TYPE_MOJIBAKE, covering(found, end), escape(text));
        }
      }
    }
  }

  /**
   * A detector of one type reports what a detector of every type reports for that type,
   * so the scans do not depend on each other.
   */
  @Test
  void testEachTypeAloneFindsWhatTheFullDetectorFinds() {
    final Rng rng = new Rng(0xD1B54A32D192ED03L);
    final List<String> types = new ArrayList<>(CLASS_TYPES);
    types.add(TextArtifact.TYPE_ZERO_WIDTH);
    types.add(TextArtifact.TYPE_UNICODE_TAG);
    final CursorArtifactDetector withoutMojibake = new CursorArtifactDetector(Set.copyOf(types));
    final CursorArtifactDetector mojibakeOnly =
        new CursorArtifactDetector(Set.of(TextArtifact.TYPE_MOJIBAKE));
    final CursorArtifactDetector all = new CursorArtifactDetector();
    for (int round = 0; round < 3000; round++) {
      final String text = generate(rng);
      final List<TextArtifact> found = withoutMojibake.detect(text);
      for (final String type : types) {
        assertEquals(ofType(found, type), new CursorArtifactDetector(Set.of(type)).detect(text),
            () -> type + " in " + escape(text));
      }
      assertEquals(ofType(all.detect(text), TextArtifact.TYPE_MOJIBAKE),
          mojibakeOnly.detect(text), () -> escape(text));
    }
  }

  /**
   * The optional types leave the round-trip mojibake unchanged and cover every other
   * default finding with its own type or a mojibake sequence; a repeated line has no
   * line break and a mojibake sequence no ASCII.
   */
  @Test
  void testOptionalTypesKeepTheDefaultFindings() {
    final Rng rng = new Rng(0x2545F4914F6CDD1DL);
    final CursorArtifactDetector base = new CursorArtifactDetector();
    final CursorArtifactDetector extended = base.withMojibakeSequences().withRepeatedLines(3);
    for (int round = 0; round < 3000; round++) {
      String text = generate(rng);
      if (rng.below(4) == 0) {
        final StringBuilder line = new StringBuilder("Header ");
        generate(rng).codePoints().forEach(c -> line.appendCodePoint(isLineBreak(c) ? ' ' : c));
        line.append('\n');
        text = line + text + "\n" + line + line;
      }
      final String source = text;
      final List<TextArtifact> before = base.detect(text);
      final List<TextArtifact> found = extended.detect(text);
      checkStructure(text, found, extended);
      assertEquals(ofType(before, TextArtifact.TYPE_MOJIBAKE),
          ofType(found, TextArtifact.TYPE_MOJIBAKE), () -> escape(source));
      for (final TextArtifact artifact : before) {
        for (int i = artifact.span().getStart(); i < artifact.span().getEnd(); i++) {
          final String cover = covering(found, i);
          assertTrue(artifact.type().equals(cover)
              || TextArtifact.TYPE_MOJIBAKE_SEQUENCE.equals(cover),
              () -> artifact + " is " + cover + " in " + escape(source));
        }
      }
      for (final TextArtifact artifact : found) {
        final String covered = artifact.span().getCoveredText(text).toString();
        if (TextArtifact.TYPE_REPEATED_LINE.equals(artifact.type())) {
          assertTrue(covered.codePoints().noneMatch(ArtifactPropertyTest::isLineBreak),
              () -> escape(source));
        } else if (TextArtifact.TYPE_MOJIBAKE_SEQUENCE.equals(artifact.type())) {
          assertTrue(covered.chars().allMatch(c -> c >= 0x80), () -> escape(source));
        }
      }
    }
  }

  /** Writes a failing text with escapes, so the message shows every code unit. */
  private static String escape(String text) {
    final StringBuilder out = new StringBuilder();
    for (int i = 0; i < text.length(); i++) {
      final char c = text.charAt(i);
      if (c >= 0x20 && c < 0x7F) {
        out.append(c);
      } else {
        out.append(String.format("\\u%04X", (int) c));
      }
    }
    return out.toString();
  }
}
