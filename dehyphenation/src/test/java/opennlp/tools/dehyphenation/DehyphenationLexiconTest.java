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
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Predicate;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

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

  /**
   * Text without a hyphenation break comes back unchanged, and the lexicon is not asked.
   *
   * @param text The text without a break.
   */
  @ParameterizedTest
  @ValueSource(strings = {"well-known", "litiga-", "litiga-\n", "litiga- \r\n ",
      "litiga-\n\ntion", "litiga-\n\ftion", "litiga -\ntion", "ver-\n3", "end-\n.",
      "well\u2011\nknown", "litiga\u2013\ntion", "\u6771\u4EAC-\n\u5927\u962A", "3-\nword",
      "a\uD800-\nb", "-\nword"})
  void testTextWithoutABreakIsNotLookedUp(String text) {
    final RecordingLexicon known = new RecordingLexicon("well", "known", "litigation");

    Assertions.assertSame(text, new DehyphenationCharSequenceNormalizer(known).normalize(text));
    Assertions.assertEquals(List.of(), known.asked);
  }

  /**
   * An apostrophe ends the word, so an elided article or a possessive is not part of the
   * lookup.
   */
  @Test
  void testApostrophesEndTheWord() {
    final RecordingLexicon known = new RecordingLexicon("application", "McDonald");
    final DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(known);

    Assertions.assertEquals("l'application", normalizer.normalize("l'appli-\ncation").toString());
    Assertions.assertEquals("l\u2019application",
        normalizer.normalize("l\u2019appli-\ncation").toString());
    Assertions.assertEquals("McDonald's", normalizer.normalize("Mc-\nDonald's").toString());
    Assertions.assertEquals(List.of("application", "application", "McDonald"), known.asked);
  }

  /** Supplementary letters are looked up whole and their offsets are UTF-16 code units. */
  @Test
  void testSupplementaryLettersAreLookedUpWhole() {
    final String joined = "\uD801\uDC00\uD801\uDC01\uD801\uDC02";
    final RecordingLexicon known = new RecordingLexicon(joined);
    final String text = "\uD801\uDC00\uD801\uDC01-\n\uD801\uDC02 x";

    final AlignedText aligned = new DehyphenationCharSequenceNormalizer(known)
        .normalizeAligned(text);

    Assertions.assertEquals(joined + " x", aligned.normalizedString());
    Assertions.assertEquals(joined, known.asked.getFirst());
    Assertions.assertEquals(new Span(0, 8), aligned.toOriginalSpan(0, 6));
    Assertions.assertEquals(new Span(9, 10), aligned.toOriginalSpan(7, 8));
  }

  /** A kept hyphen of a supplementary code point is kept as written. */
  @Test
  void testSupplementaryHyphenIsKeptAsWritten() {
    final String text = "\uD803\uDE80\uD803\uDE81\uD803\uDEAD\n\uD803\uDE82";
    final DehyphenationCharSequenceNormalizer normalizer =
        lexicon("\uD803\uDE80\uD803\uDE81", "\uD803\uDE82");

    final AlignedText aligned = normalizer.normalizeAligned(text);

    Assertions.assertEquals("\uD803\uDE80\uD803\uDE81\uD803\uDEAD\uD803\uDE82",
        aligned.normalizedString());
    Assertions.assertEquals(new Span(4, 6), aligned.toOriginalSpan(4, 6));
    Assertions.assertEquals(new Span(7, 9), aligned.toOriginalSpan(6, 8));
  }

  /** Every line break, with trailing whitespace and indentation, is removed at a kept hyphen. */
  @Test
  void testEveryLineBreakIsRemovedWithItsWhitespace() {
    final DehyphenationCharSequenceNormalizer normalizer = lexicon("well", "known");
    for (final String lineBreak : List.of("\n", "\u000B", "\f", "\r", "\r\n", "\u0085",
        "\u2028", "\u2029")) {
      final String text = "a well- \t" + lineBreak + "\u00A0 known b";
      final AlignedText aligned = normalizer.normalizeAligned(text);
      Assertions.assertEquals("a well-known b", aligned.normalizedString());
      Assertions.assertEquals(new Span(2, text.length() - 2), aligned.toOriginalSpan(2, 12));
    }
  }

  /** The spans of the parts of a kept-hyphen word leave out the deleted line break. */
  @Test
  void testKeptHyphenPartsMapToTightSpans() {
    final String text = "a well-\n  known firm";
    final AlignedText aligned = lexicon("well", "known").normalizeAligned(text);

    Assertions.assertEquals("a well-known firm", aligned.normalizedString());
    Assertions.assertEquals(new Span(2, 6), aligned.toOriginalSpan(2, 6));
    Assertions.assertEquals(new Span(6, 7), aligned.toOriginalSpan(6, 7));
    Assertions.assertEquals(new Span(10, 15), aligned.toOriginalSpan(7, 12));
    Assertions.assertEquals(new Span(2, 15), aligned.toOriginalSpan(2, 12));
    Assertions.assertEquals(new Span(7, 7), aligned.toNormalizedSpan(7, 10));
  }

  /**
   * A capitalized continuation keeps the hyphen when the lexicon does not know the word, and
   * text in capitals joins.
   */
  @Test
  void testCapitalizedContinuationsWithALexicon() {
    final DehyphenationCharSequenceNormalizer normalizer = lexicon();

    Assertions.assertEquals("NATO-Gipfel", normalize(normalizer, "NATO-\nGipfel"));
    Assertions.assertEquals("x-\u01C5ab", normalize(normalizer, "x-\n\u01C5ab"));
    Assertions.assertEquals("\u0421\u0430\u043D\u043A\u0442-\u041F\u0435\u0442\u0435\u0440",
        normalize(normalizer, "\u0421\u0430\u043D\u043A\u0442-\n\u041F\u0435\u0442\u0435\u0440"));
    Assertions.assertEquals("\u041F\u0415\u0422\u0415\u0420\u0411\u0423\u0420\u0413",
        normalize(normalizer, "\u041F\u0415\u0422\u0415\u0420-\n\u0411\u0423\u0420\u0413"));
    Assertions.assertEquals("McDonald", normalize(lexicon("mcdonald"), "Mc-\nDonald"));
  }

  /**
   * A chain of eight breaks is searched as one word, and a chain of nine falls back to the
   * rule for each break.
   */
  @Test
  void testChainSearchCoversEightBreaks() {
    Assertions.assertEquals("a-b-c-d-e-f-g-h-i",
        normalize(lexicon("a-b-c-d-e-f-g-h-i"), "a-\nb-\nc-\nd-\ne-\nf-\ng-\nh-\ni"));
    Assertions.assertEquals("abcdefghij",
        normalize(lexicon("a-b-c-d-e-f-g-h-i-j"), "a-\nb-\nc-\nd-\ne-\nf-\ng-\nh-\ni-\nj"));
    Assertions.assertEquals("abcdefghij",
        normalize(lexicon("abcdefghij"), "a-\nb-\nc-\nd-\ne-\nf-\ng-\nh-\ni-\nj"));
  }

  /**
   * The lookups for one chain are bounded: an unknown word with eight breaks takes 279
   * distinct words, one with nine breaks takes 19, and each chain is looked up on its own.
   */
  @Test
  void testLookupsPerChainAreBounded() {
    final RecordingLexicon known = new RecordingLexicon();
    final DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(known);

    normalizer.normalize("a-\nb-\nc-\nd-\ne-\nf-\ng-\nh-\ni");
    Assertions.assertEquals(279, known.asked.size());
    Assertions.assertEquals(279, Set.copyOf(known.asked).size());

    known.asked.clear();
    normalizer.normalize("a-\nb-\nc-\nd-\ne-\nf-\ng-\nh-\ni-\nj");
    Assertions.assertEquals(19, known.asked.size());

    known.asked.clear();
    normalizer.normalize("litiga-\ntion ".repeat(1000));
    Assertions.assertEquals(3000, known.asked.size());
  }

  /**
   * A normalizer with a thread-safe lexicon gives the serial results from several threads.
   *
   * @throws InterruptedException Thrown if the test is interrupted.
   * @throws ExecutionException Thrown if a normalization task fails.
   */
  @Test
  void testConcurrentCallsMatchSerialResults() throws InterruptedException, ExecutionException {
    final DehyphenationCharSequenceNormalizer normalizer =
        lexicon("well", "known", "litigation", "co-op", "mother-in-law");
    final List<String> texts = List.of("a well-\nknown litiga-\ntion", "the co-\nop",
        "my mother-\nin-\nlaw", "Anglo-\nAmerican", "inter-\nnation-\nal");
    final List<String> expected = new ArrayList<>();
    for (final String text : texts) {
      expected.add(normalizer.normalize(text).toString());
    }
    final List<Callable<String>> tasks = new ArrayList<>();
    for (int i = 0; i < 64; i++) {
      final String text = texts.get(i % texts.size());
      tasks.add(() -> normalizer.normalizeAligned(new StringBuilder(text)).normalizedString());
    }
    try (ExecutorService executor = Executors.newFixedThreadPool(4)) {
      final List<Future<String>> results = executor.invokeAll(tasks);
      for (int i = 0; i < results.size(); i++) {
        Assertions.assertEquals(expected.get(i % texts.size()), results.get(i).get());
      }
    }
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
