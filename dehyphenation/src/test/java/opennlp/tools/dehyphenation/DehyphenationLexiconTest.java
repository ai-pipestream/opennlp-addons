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

package opennlp.tools.dehyphenation;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.NotSerializableException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.Predicate;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;

/** Tests the lexicon that decides whether a hyphen at a line break is kept. */
class DehyphenationLexiconTest {

  private static DehyphenationCharSequenceNormalizer lexicon(String... words) {
    final Set<String> known = Set.of(words);
    return new DehyphenationCharSequenceNormalizer(known::contains);
  }

  private static String normalize(DehyphenationCharSequenceNormalizer normalizer, String text) {
    final String plain = normalizer.normalize(text).toString();
    Assertions.assertEquals(plain, normalizer.normalizeAligned(text).normalizedString());
    return plain;
  }

  @Test
  void testManualExample() {
    Set<String> words = Set.of("well", "known", "litigation");
    DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(words::contains);

    String joined = normalizer.normalize("a well-\nknown litiga-\ntion").toString();

    Assertions.assertEquals("a well-known litigation", joined);
  }

  @Test
  void testJoinedWordInTheLexiconDeletesTheHyphen() {
    final DehyphenationCharSequenceNormalizer normalizer =
        lexicon("football", "foot", "bad", "ball");

    Assertions.assertEquals("football and bad-ball",
        normalize(normalizer, "foot-\nball and bad-\nball"));
  }

  @Test
  void testHyphenatedFormInTheLexiconKeepsTheHyphen() {
    Assertions.assertEquals("ponies at the co-op",
        normalize(lexicon("ponies", "co-op"), "pon-\nies at the co-\nop"));
  }

  @Test
  void testChainsOfBreaksInOneWord() {
    final DehyphenationCharSequenceNormalizer normalizer =
        lexicon("mother-in-law", "well", "informed");

    Assertions.assertEquals("mother-in-law and well-informed",
        normalize(normalizer, "mother-\nin-\nlaw and well-\nin-\nformed"));
  }

  @Test
  void testExtractedProse() {
    final DehyphenationCharSequenceNormalizer normalizer = lexicon("litigation", "well",
        "known", "McDonald", "state", "of", "the", "art", "international");
    final String text = "The well-\n  known firm of Mc-\nDonald handled the litiga-\ntion with "
        + "state-of-the-\nart inter-\nnation-\nal care.";

    final AlignedText aligned = normalizer.normalizeAligned(text);

    Assertions.assertEquals("The well-known firm of McDonald handled the litigation with "
        + "state-of-the-art international care.", aligned.normalizedString());
    assertMapsBack(aligned, "well-known", "well-\n  known");
    assertMapsBack(aligned, "McDonald", "Mc-\nDonald");
    assertMapsBack(aligned, "litigation", "litiga-\ntion");
    assertMapsBack(aligned, "international", "inter-\nnation-\nal");
  }

  private static void assertMapsBack(AlignedText aligned, String joined, String source) {
    final int at = aligned.normalizedString().indexOf(joined);
    final int from = aligned.original().toString().indexOf(source);
    Assertions.assertEquals(new Span(from, from + source.length()),
        aligned.toOriginalSpan(at, at + joined.length()), joined);
  }

  @Test
  void testLexiconContentDecides() {
    Assertions.assertEquals("wellknown", normalize(lexicon("wellknown"), "well-\nknown"));
    Assertions.assertEquals("well-known", normalize(lexicon("well-known"), "well-\nknown"));
    Assertions.assertEquals("well-known", normalize(lexicon("well", "known"), "well-\nknown"));
    // Lookups fall back to the lowercase form.
    Assertions.assertEquals("Well-Known", normalize(lexicon("well", "known"), "Well-\nKnown"));
  }

  @Test
  void testUnknownWordsFallBackToTheDefaultRules() {
    final DehyphenationCharSequenceNormalizer normalizer = lexicon();

    Assertions.assertEquals("litigation", normalize(normalizer, "litiga-\ntion"));
    Assertions.assertEquals("LITIGATION", normalize(normalizer, "LITIGA-\nTION"));
    // A capitalized continuation keeps the hyphen, and the break is removed.
    Assertions.assertEquals("Anglo-American", normalize(normalizer, "Anglo-\nAmerican"));
  }

  @Test
  void testSoftHyphenIsAlwaysDeleted() {
    Assertions.assertEquals("wellknown",
        normalize(lexicon("well", "known"), "well\u00AD\nknown"));
  }

  @Test
  void testTypesetHyphenIsKeptAsWritten() {
    Assertions.assertEquals("well\u2010known",
        normalize(lexicon("well", "known"), "well\u2010\nknown"));
  }

  @Test
  void testTextWithoutABreakIsNotCopied() {
    final List<CharSequence> asked = new ArrayList<>();
    final DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(word -> asked.add(word) && false);
    final String text = "well-known, no break";

    Assertions.assertSame(text, normalizer.normalize(text));
    Assertions.assertEquals(List.of(), asked);
  }

  @Test
  void testLongChainsDecidePerBreak() {
    final StringBuilder text = new StringBuilder("ab");
    for (int i = 0; i < 9; i++) {
      text.append("-\ncd");
    }
    // Nine breaks exceed the chain search, so each break uses the pair rule.
    Assertions.assertEquals("ab-cd-cd-cd-cd-cd-cd-cd-cd-cd",
        normalize(lexicon("ab", "cd"), text.toString()));
  }

  /** A word with digits is looked up whole, not from the first letter after the digits. */
  @Test
  void testWordsWithDigitsAreAskedWhole() {
    final RecordingLexicon known = new RecordingLexicon("3rd", "party");

    Assertions.assertEquals("3rd-party",
        new DehyphenationCharSequenceNormalizer(known).normalize("3rd-\nparty").toString());
    Assertions.assertEquals("3rdparty", known.asked.getFirst());
  }

  /**
   * A hyphen, non-breaking hyphen or soft hyphen between letters on the same line belongs to
   * the word, whichever character it is.
   */
  @Test
  void testInlineHyphensOfEveryKindBelongToTheWord() {
    final DehyphenationCharSequenceNormalizer normalizer = lexicon("mother-in-law");

    Assertions.assertEquals("mother-in-law", normalize(normalizer, "mother-in-\nlaw"));
    Assertions.assertEquals("mother\u2010in\u2010law",
        normalize(normalizer, "mother\u2010in\u2010\nlaw"));
    Assertions.assertEquals("mother\u2011in-law", normalize(normalizer, "mother\u2011in-\nlaw"));
    Assertions.assertEquals("Lebens\u00ADmittelindustrie",
        normalize(lexicon("lebensmittelindustrie", "mittel", "industrie"),
            "Lebens\u00ADmittel-\nindustrie"));
  }

  /** The lexicon is asked about each word once, as written and then in lowercase. */
  @Test
  void testEachWordIsAskedOnce() {
    final RecordingLexicon known = new RecordingLexicon();

    Assertions.assertEquals("Litigation",
        new DehyphenationCharSequenceNormalizer(known).normalize("Litiga-\ntion").toString());
    Assertions.assertEquals(List.of("Litigation", "litigation", "Litiga", "litiga", "Litiga-tion",
        "litiga-tion"), known.asked);
  }

  /** A break at a soft hyphen is always joined, so the lexicon is not asked about it. */
  @Test
  void testSoftHyphenBreaksAreNotLookedUp() {
    final RecordingLexicon known = new RecordingLexicon();
    final DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(known);

    Assertions.assertEquals("McDonald", normalizer.normalize("Mc\u00AD\nDonald").toString());
    Assertions.assertEquals("abc", normalizer.normalize("a\u00AD\nb\u00AD\nc").toString());
    Assertions.assertEquals(List.of(), known.asked);
  }

  @Test
  void testRejectsNullLexicon() {
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new DehyphenationCharSequenceNormalizer(null));
  }

  @Test
  void testSerializableLexiconSurvivesSerialization() throws IOException, ClassNotFoundException {
    final Predicate<CharSequence> known =
        (Predicate<CharSequence> & Serializable) word -> "wellknown".contentEquals(word);
    final DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(known);

    final DehyphenationCharSequenceNormalizer restored = roundTrip(normalizer);

    Assertions.assertNotSame(DehyphenationCharSequenceNormalizer.getInstance(), restored);
    Assertions.assertEquals("wellknown", restored.normalize("well-\nknown").toString());
    Assertions.assertEquals("Anglo-American", restored.normalize("Anglo-\nAmerican").toString());
  }

  @Test
  void testOtherLexiconsAreNotSerializable() {
    Assertions.assertThrows(NotSerializableException.class, () -> roundTrip(lexicon("well")));
  }

  /** A word list that records every word it is asked about, in order. */
  private static final class RecordingLexicon implements Predicate<CharSequence> {

    private final Set<String> words;
    private final List<String> asked = new ArrayList<>();

    /**
     * Initializes a recording lexicon.
     *
     * @param words The known words.
     */
    private RecordingLexicon(String... words) {
      this.words = Set.of(words);
    }

    /** {@inheritDoc} */
    @Override
    public boolean test(CharSequence word) {
      asked.add(word.toString());
      return words.contains(word.toString());
    }
  }

  private static DehyphenationCharSequenceNormalizer roundTrip(
      DehyphenationCharSequenceNormalizer normalizer) throws IOException, ClassNotFoundException {
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream output = new ObjectOutputStream(bytes)) {
      output.writeObject(normalizer);
    }
    try (ObjectInputStream input = new ObjectInputStream(
        new ByteArrayInputStream(bytes.toByteArray()))) {
      return (DehyphenationCharSequenceNormalizer) input.readObject();
    }
  }
}
