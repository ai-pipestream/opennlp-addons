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

import java.io.Serial;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.Alignment;
import opennlp.tools.util.normalizer.CodePointSet;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.UnicodeWhitespace;

/**
 * Joins words split by a hyphen and a line break, such as
 * {@code "litiga-\ntion"} to {@code "litigation"}.
 *
 * <p>The hyphen must have a letter, optionally followed by combining marks, immediately
 * before it and a forced line break after it. Horizontal whitespace may come between the
 * hyphen and the break and between the break and the next letter; the join deletes it.
 * Supported hyphens are {@code U+002D HYPHEN-MINUS}, {@code U+00AD SOFT HYPHEN},
 * {@code U+2010 HYPHEN}, and the hyphens other scripts use at a line end:
 * {@code U+058A ARMENIAN HYPHEN}, {@code U+1400 CANADIAN SYLLABICS HYPHEN},
 * {@code U+2E17 DOUBLE OBLIQUE HYPHEN} (Fraktur) and
 * {@code U+10EAD YEZIDI HYPHENATION MARK}. Dashes, {@code U+2011 NON-BREAKING HYPHEN},
 * and the hyphens that join compounds or names, such as {@code U+05BE} and
 * {@code U+30A0}, are excluded.</p>
 *
 * <p>Breaks follow {@link UnicodeWhitespace#lineBreaks()}; CRLF counts as one.
 * The set is wider than {@link StringUtil#isLineTerminator(int)}: a vertical tab, which
 * word processors export for a manual line break, and a form feed, which marks a page end
 * in PDF text extraction, break a line too. Additional line breaks prevent a join, so a
 * page break written next to a line break, as in {@code "litiga-\n\ftion"}, and a blank
 * line keep the hyphen and the breaks. Indentation follows
 * {@link StringUtil#isUnicodeWhitespace(char)}, excluding line breaks. A hyphen and break
 * at the end of the text are kept. Letter checks support supplementary code points, and
 * an unpaired surrogate is not a letter. Offsets use UTF-16 code units.</p>
 *
 * <p>A capitalized word after the break, as in {@code "Anglo-\nAmerican"} or
 * {@code "NATO-\nGipfel"}, is the second part of a compound and keeps the hyphen. Text in
 * capitals, such as {@code "LITIGA-\nTION"}, joins, and so does a soft hyphen before any
 * letter, since it always marks a break inside one word.</p>
 *
 * <p>Han, Hiragana, Katakana and Hangul text breaks lines between characters without
 * hyphenation, so a hyphen next to a letter of these scripts is kept.</p>
 *
 * <p>By default no dictionary is used: {@code "well-\nknown"} becomes
 * {@code "wellknown"}. A normalizer built with a lexicon decides per break instead, and
 * removes the line break and indentation in every case. Consecutive breaks in one word,
 * as in {@code "mother-\nin-\nlaw"}, form a chain that is decided together:</p>
 * <ol>
 *   <li>When the word without the hyphens at the breaks is known, they are all deleted,
 *   as in {@code "litiga-\ntion"} or {@code "Mc-\nDonald"}.</li>
 *   <li>Otherwise the fewest hyphens are kept for which every hyphen-separated part is
 *   known, as in {@code "well-\nknown"}.</li>
 *   <li>Otherwise the fewest hyphens are kept for which the hyphenated word is known, as
 *   in {@code "co-\nop"}.</li>
 *   <li>Otherwise each hyphen is kept when the hyphenated pair or both of its parts are
 *   known, or when the word after the break is capitalized.</li>
 * </ol>
 * <p>Rules 2 and 3 try up to 2<sup>n</sup> choices for a chain of n breaks, so a chain of
 * more than eight breaks goes from rule 1 to rule 4. A soft hyphen is always deleted, and
 * a chain of soft hyphens is joined without a lookup. A kept hyphen is kept as written.</p>
 *
 * <p>Only words that contain a qualifying break are looked up. A word is a
 * run of letters, decimal digits and combining marks; {@code U+002D}, {@code U+00AD},
 * {@code U+2010} and {@code U+2011} between two letters or digits on one line belong to
 * it, and any other character, such as an apostrophe, ends it, so {@code "l'appli-\ncation"}
 * is looked up as {@code "application"}. The lexicon gets each hyphen as {@code U+002D}
 * and no soft hyphen, and gets the lowercase form after the written one when they differ.
 * Each word is looked up at most once per chain.</p>
 *
 * <p>Text without a matching break is returned without copying. Aligned normalization
 * maps joined-word spans back to the original text, including the deleted break; the
 * parts of a word whose hyphen is kept map to their own text. Use
 * {@link RetokenizingTermVectorAnnotator} to build term vectors from the joined words.</p>
 *
 * <p>Instances keep no state between calls. The shared instance is thread-safe, and an
 * instance with a lexicon is thread-safe when the lexicon is. Deserializing a normalizer
 * without a lexicon returns {@link #getInstance()}; one with a lexicon is serializable
 * when the lexicon is.</p>
 *
 * @since 3.0.0
 */
public class DehyphenationCharSequenceNormalizer implements OffsetAwareNormalizer {

  @Serial
  private static final long serialVersionUID = -2660141215575939348L;

  /** U+00AD SOFT HYPHEN, which marks a break inside one word. */
  private static final int SOFT_HYPHEN = 0x00AD;

  /** The hyphens that may end a line inside a hyphenated word. */
  private static final CodePointSet HYPHENS =
      CodePointSet.of(0x002D, SOFT_HYPHEN, 0x058A, 0x1400, 0x2010, 0x2E17, 0x10EAD);

  /**
   * The characters that stay inside a word when they stand between two letters or digits
   * on one line: U+002D, U+00AD, U+2010 HYPHEN and U+2011 NON-BREAKING HYPHEN.
   */
  private static final CodePointSet WORD_JOINERS =
      CodePointSet.of(0x002D, SOFT_HYPHEN, 0x2010, 0x2011);

  private static final CodePointSet LINE_BREAKS = UnicodeWhitespace.lineBreakCodePointSet();

  /** The longest chain of breaks in one word whose hyphens are searched together. */
  private static final int MAX_CHAIN_SEARCH = 8;

  private static final DehyphenationCharSequenceNormalizer INSTANCE =
      new DehyphenationCharSequenceNormalizer();

  /**
   * The words that decide whether a hyphen is kept, or {@code null} for the default rules.
   * The normalizer is serializable when this predicate is.
   */
  @SuppressWarnings("serial")
  private final Predicate<CharSequence> lexicon;

  /** One qualifying break: the hyphen offset and the offset of the continuing letter. */
  private record Break(int hyphen, int end) {
  }

  /**
   * Initializes a normalizer that applies the default rules, without a lexicon. It behaves
   * like {@link #getInstance()}.
   */
  public DehyphenationCharSequenceNormalizer() {
    lexicon = null;
  }

  /**
   * Initializes a normalizer whose lexicon decides whether a hyphen at a line break is
   * kept. Any word test fits, such as a word list or a Hunspell or Morfologik dictionary.
   * The class documentation lists the rules and the words the lexicon is asked about.
   *
   * @param lexicon The test for known words. Must not be {@code null}. It must be safe
   *                for concurrent use if the normalizer is shared between threads, and
   *                serializable if the normalizer is serialized.
   * @throws IllegalArgumentException Thrown if {@code lexicon} is {@code null}.
   */
  public DehyphenationCharSequenceNormalizer(Predicate<CharSequence> lexicon) {
    this.lexicon = ParamChecks.requireNonNullArg(lexicon, "lexicon");
  }

  /** {@return the shared, stateless instance} */
  public static DehyphenationCharSequenceNormalizer getInstance() {
    return INSTANCE;
  }

  /** {@return the shared instance after deserialization, unless a lexicon is set} */
  @Serial
  private Object readResolve() {
    return lexicon == null ? INSTANCE : this;
  }

  /**
   * {@inheritDoc}
   *
   * Returns {@code text} without copying when no join is needed.
   */
  @Override
  public CharSequence normalize(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final List<Span> deletions = deletions(text);
    if (deletions.isEmpty()) {
      return text;
    }
    final StringBuilder out = new StringBuilder(text.length());
    int cursor = 0;
    for (final Span deletion : deletions) {
      out.append(text, cursor, deletion.getStart());
      cursor = deletion.getEnd();
    }
    return out.append(text, cursor, text.length()).toString();
  }

  /**
   * {@inheritDoc}
   *
   * Joined-word spans map back to the original text, including the deleted break.
   */
  @Override
  public AlignedText normalizeAligned(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final int length = text.length();
    final StringBuilder out = new StringBuilder(length);
    final Alignment.Builder alignment = new Alignment.Builder(length);
    int cursor = 0;
    for (final Span deletion : deletions(text)) {
      out.append(text, cursor, deletion.getStart());
      alignment.equal(deletion.getStart() - cursor);
      alignment.replace(deletion.length(), 0);
      cursor = deletion.getEnd();
    }
    out.append(text, cursor, length);
    alignment.equal(length - cursor);
    return new AlignedText(text, out.toString(), alignment.build(length));
  }

  /**
   * Finds the text to delete: each hyphen with its line break and indentation, or only
   * the break and indentation when the hyphen is kept.
   *
   * @param text The input text.
   * @return The deletions in text order, possibly empty.
   */
  private List<Span> deletions(CharSequence text) {
    List<Span> deletions = List.of();
    int i = 0;
    while (i < text.length()) {
      final int end = breakEnd(text, i);
      if (end < 0) {
        i++;
        continue;
      }
      if (deletions.isEmpty()) {
        deletions = new ArrayList<>();
      }
      if (lexicon != null) {
        i = resolveChain(text, i, end, deletions);
      } else if (Character.codePointAt(text, i) != SOFT_HYPHEN && isCompound(text, i, end)) {
        i++;
      } else {
        deletions.add(new Span(i, end));
        i = end;
      }
    }
    return deletions;
  }

  /**
   * Decides the chain of breaks in the word that continues after a break and records
   * its deletions.
   *
   * @param text The input text.
   * @param hyphen The first hyphen of the chain.
   * @param end The offset of the letter after the first break.
   * @param deletions The list to add the deletions to.
   * @return The offset of the letter after the last break of the chain.
   */
  private int resolveChain(CharSequence text, int hyphen, int end, List<Span> deletions) {
    final List<Break> breaks = new ArrayList<>();
    final List<String> segments = new ArrayList<>();
    segments.add(lookupForm(text, wordStart(text, hyphen), hyphen));
    Break last = new Break(hyphen, end);
    while (true) {
      breaks.add(last);
      final int segmentEnd = wordEnd(text, last.end());
      segments.add(lookupForm(text, last.end(), segmentEnd));
      final int next = segmentEnd < text.length() ? breakEnd(text, segmentEnd) : -1;
      if (next < 0) {
        break;
      }
      last = new Break(segmentEnd, next);
    }
    final boolean[] keep = keptHyphens(text, breaks, segments);
    for (int b = 0; b < breaks.size(); b++) {
      final int at = breaks.get(b).hyphen();
      final int from = keep[b] ? at + Character.charCount(Character.codePointAt(text, at)) : at;
      deletions.add(new Span(from, breaks.get(b).end()));
    }
    return last.end();
  }

  /**
   * Chooses the hyphens to keep in one chain of breaks, in the order the class
   * documentation lists. The lexicon is asked about each word at most once per chain.
   *
   * @param text The input text.
   * @param breaks The breaks of the chain.
   * @param segments The word parts around the breaks, one more than the breaks.
   * @return Whether each hyphen is kept.
   */
  private boolean[] keptHyphens(CharSequence text, List<Break> breaks, List<String> segments) {
    final int count = breaks.size();
    final boolean[] keep = new boolean[count];
    boolean keepable = false;
    for (final Break at : breaks) {
      keepable |= Character.codePointAt(text, at.hyphen()) != SOFT_HYPHEN;
    }
    if (!keepable) {
      return keep;
    }
    final Map<String, Boolean> answers = new HashMap<>();
    final String joined = String.join("", segments);
    if (joined.indexOf('-') < 0 && isKnown(joined, answers)) {
      return keep;
    }
    if (count <= MAX_CHAIN_SEARCH) {
      int keepableMask = 0;
      for (int b = 0; b < count; b++) {
        if (Character.codePointAt(text, breaks.get(b).hyphen()) != SOFT_HYPHEN) {
          keepableMask |= 1 << b;
        }
      }
      int mask = search(segments, keepableMask, 0, false, answers);
      if (mask < 0) {
        mask = search(segments, keepableMask, 1, true, answers);
      }
      if (mask >= 0) {
        for (int b = 0; b < count; b++) {
          keep[b] = (mask & 1 << b) != 0;
        }
        return keep;
      }
    }
    for (int b = 0; b < count; b++) {
      final Break at = breaks.get(b);
      if (Character.codePointAt(text, at.hyphen()) == SOFT_HYPHEN) {
        continue;
      }
      final String left = segments.get(b);
      final String right = segments.get(b + 1);
      final String leftPart = left.substring(left.lastIndexOf('-') + 1);
      final int rightHyphen = right.indexOf('-');
      final String rightPart = rightHyphen < 0 ? right : right.substring(0, rightHyphen);
      keep[b] = isKnown(leftPart + "-" + rightPart, answers)
          || (isKnown(leftPart, answers) && isKnown(rightPart, answers))
          || isCompound(text, at.hyphen(), at.end());
    }
    return keep;
  }

  /**
   * Searches the kept-hyphen choices in order of the number kept.
   *
   * @param segments The word parts around the breaks.
   * @param keepable The bit mask of hyphens that may be kept.
   * @param fewest The fewest hyphens to keep.
   * @param whole {@code true} to require the hyphenated word to be known, {@code false}
   *              to require each of its hyphen-separated parts to be known.
   * @param answers The lexicon answers of this chain, by word.
   * @return The first mask of kept hyphens that satisfies the test, or {@code -1}.
   */
  private int search(List<String> segments, int keepable, int fewest, boolean whole,
      Map<String, Boolean> answers) {
    final int breaks = segments.size() - 1;
    for (int kept = fewest; kept <= breaks; kept++) {
      for (int mask = 0; mask < 1 << breaks; mask++) {
        if ((mask & ~keepable) != 0 || Integer.bitCount(mask) != kept) {
          continue;
        }
        final String candidate = candidate(segments, mask);
        if (whole ? isKnown(candidate, answers) : allPartsKnown(candidate, answers)) {
          return mask;
        }
      }
    }
    return -1;
  }

  /**
   * Joins the word parts, with a hyphen-minus at each kept break.
   *
   * @param segments The word parts around the breaks.
   * @param mask The bit mask of kept hyphens.
   * @return The candidate word.
   */
  private String candidate(List<String> segments, int mask) {
    final StringBuilder word = new StringBuilder(segments.getFirst());
    for (int b = 1; b < segments.size(); b++) {
      if ((mask & 1 << (b - 1)) != 0) {
        word.append('-');
      }
      word.append(segments.get(b));
    }
    return word.toString();
  }

  /**
   * Tests whether every hyphen-separated part of a word is known.
   *
   * @param word The word.
   * @param answers The lexicon answers of this chain, by word.
   * @return {@code true} if no part is empty or unknown.
   */
  private boolean allPartsKnown(String word, Map<String, Boolean> answers) {
    int start = 0;
    while (true) {
      final int hyphen = word.indexOf('-', start);
      final int end = hyphen < 0 ? word.length() : hyphen;
      if (!isKnown(word.substring(start, end), answers)) {
        return false;
      }
      if (hyphen < 0) {
        return true;
      }
      start = hyphen + 1;
    }
  }

  /**
   * Asks the lexicon about a word and, when it differs, its lowercase form.
   *
   * @param word The word.
   * @param answers The lexicon answers of this chain, by word.
   * @return {@code true} if the word is known.
   */
  private boolean isKnown(String word, Map<String, Boolean> answers) {
    if (word.isEmpty()) {
      return false;
    }
    if (ask(word, answers)) {
      return true;
    }
    final String lower = StringUtil.toLowerCase(word);
    return !lower.equals(word) && ask(lower, answers);
  }

  /**
   * Asks the lexicon about a word unless the chain already has the answer.
   *
   * @param word The word.
   * @param answers The lexicon answers of this chain, by word.
   * @return The answer of the lexicon.
   */
  private boolean ask(String word, Map<String, Boolean> answers) {
    final Boolean known = answers.get(word);
    if (known != null) {
      return known;
    }
    final boolean answer = lexicon.test(word);
    answers.put(word, answer);
    return answer;
  }

  /**
   * Finds where the word that ends at a hyphen starts.
   *
   * @param text The input text.
   * @param end The hyphen offset.
   * @return The word start.
   * @see #isJoiner(CharSequence, int, int)
   */
  private int wordStart(CharSequence text, int end) {
    int start = end;
    while (start > 0) {
      final int codePoint = Character.codePointBefore(text, start);
      final int previous = start - Character.charCount(codePoint);
      if (isWordCodePoint(codePoint) || isJoiner(text, previous, codePoint)) {
        start = previous;
      } else {
        break;
      }
    }
    return start;
  }

  /**
   * Finds where the word that starts after a break ends.
   *
   * @param text The input text.
   * @param start The offset of the first letter.
   * @return The word end.
   * @see #isJoiner(CharSequence, int, int)
   */
  private int wordEnd(CharSequence text, int start) {
    int end = start;
    while (end < text.length()) {
      final int codePoint = Character.codePointAt(text, end);
      if (isWordCodePoint(codePoint) || isJoiner(text, end, codePoint)) {
        end += Character.charCount(codePoint);
      } else {
        break;
      }
    }
    return end;
  }

  /**
   * Tests whether a hyphen stays inside a word: it is one of {@link #WORD_JOINERS} and has
   * a letter or digit, optionally followed by combining marks, before it and a letter or
   * digit after it.
   *
   * @param text The input text.
   * @param at The offset of the code point.
   * @param codePoint The code point at {@code at}.
   * @return {@code true} if the code point joins two parts of one word.
   */
  private boolean isJoiner(CharSequence text, int at, int codePoint) {
    if (!WORD_JOINERS.contains(codePoint)) {
      return false;
    }
    final int after = at + Character.charCount(codePoint);
    final int letterEnd = skipMarksBackward(text, at);
    return after < text.length() && letterEnd > 0
        && Character.isLetterOrDigit(Character.codePointBefore(text, letterEnd))
        && Character.isLetterOrDigit(Character.codePointAt(text, after));
  }

  /**
   * Copies part of a word in the form the lexicon is asked about: every hyphen in
   * {@link #WORD_JOINERS} becomes {@code U+002D}, except the soft hyphen, which is left out.
   *
   * @param text The input text.
   * @param start The start offset of the part.
   * @param end The end offset of the part.
   * @return The part as the lexicon sees it.
   */
  private String lookupForm(CharSequence text, int start, int end) {
    final StringBuilder part = new StringBuilder(end - start);
    int i = start;
    while (i < end) {
      final int codePoint = Character.codePointAt(text, i);
      if (WORD_JOINERS.contains(codePoint)) {
        if (codePoint != SOFT_HYPHEN) {
          part.append('-');
        }
      } else {
        part.appendCodePoint(codePoint);
      }
      i += Character.charCount(codePoint);
    }
    return part.toString();
  }

  /**
   * Checks for a code point that is part of a word.
   *
   * @param codePoint The code point to check.
   * @return Whether the code point is a letter, a decimal digit or a combining mark.
   */
  private boolean isWordCodePoint(int codePoint) {
    return Character.isLetterOrDigit(codePoint) || isMark(codePoint);
  }

  /**
   * Tests whether a break joins the parts of a compound, by the capitalization of the
   * word after it.
   *
   * @param text The input text.
   * @param hyphen The hyphen offset.
   * @param end The offset of the letter after the break.
   * @return {@code true} if the hyphen joins a compound.
   */
  private boolean isCompound(CharSequence text, int hyphen, int end) {
    final int before = Character.codePointBefore(text, skipMarksBackward(text, hyphen));
    return isCapitalized(text, before, end, Character.codePointAt(text, end));
  }

  /**
   * Checks for a hyphenation break between letters. Combining marks after the letter
   * before the hyphen are allowed.
   *
   * @param text The input text.
   * @param hyphen The candidate hyphen offset.
   * @return The offset of the letter after the break, or {@code -1} if the hyphen does
   *         not end a line inside a word. The capitalization of the next word is not
   *         checked here.
   */
  private int breakEnd(CharSequence text, int hyphen) {
    final int codePoint = Character.codePointAt(text, hyphen);
    if (!HYPHENS.contains(codePoint)) {
      return -1;
    }
    final int letterEnd = skipMarksBackward(text, hyphen);
    if (letterEnd == 0) {
      return -1;
    }
    final int before = Character.codePointBefore(text, letterEnd);
    if (!Character.isLetter(before)) {
      return -1;
    }
    final int length = text.length();
    int end = skipHorizontalWhitespace(text, hyphen + Character.charCount(codePoint));
    if (end >= length) {
      return -1;
    }
    final char breakStart = text.charAt(end);
    if (!isLineBreak(breakStart)) {
      return -1;
    }
    end++;
    if (breakStart == '\r' && end < length && text.charAt(end) == '\n') {
      end++;  // CRLF is one break, not two
    }
    end = skipHorizontalWhitespace(text, end);
    if (end >= length) {
      return -1;
    }
    final int after = Character.codePointAt(text, end);
    if (!Character.isLetter(after) || breaksWithoutHyphen(before) || breaksWithoutHyphen(after)) {
      return -1;
    }
    return end;
  }

  /**
   * Checks for a letter of a script whose lines break between any two characters without
   * hyphenation.
   *
   * @param letter The letter to check.
   * @return Whether the letter is Han, Hiragana, Katakana or Hangul.
   */
  private boolean breaksWithoutHyphen(int letter) {
    return switch (Character.UnicodeScript.of(letter)) {
      case HAN, HIRAGANA, KATAKANA, HANGUL -> true;
      default -> false;
    };
  }

  /**
   * Checks whether the word after the break is capitalized, which marks the second part of
   * a compound rather than the rest of a split word. A word in capitals after a capital
   * letter, as in {@code "LITIGA-\nTION"}, is not capitalized in this sense.
   *
   * @param text The input text.
   * @param before The letter before the hyphen.
   * @param start The offset of the first letter after the break.
   * @param first The first letter after the break.
   * @return Whether the hyphen joins a compound.
   */
  private boolean isCapitalized(CharSequence text, int before, int start, int first) {
    if (!Character.isUpperCase(first) && !Character.isTitleCase(first)) {
      return false;
    }
    if (!Character.isUpperCase(before)) {
      return true;
    }
    final int second = skipMarksForward(text, start + Character.charCount(first));
    return second < text.length() && Character.isLowerCase(Character.codePointAt(text, second));
  }

  /**
   * Steps over horizontal whitespace.
   *
   * @param text The input text.
   * @param start The offset to start at.
   * @return The offset of the first character at or after {@code start} that is not
   *         horizontal whitespace, or the text length.
   */
  private int skipHorizontalWhitespace(CharSequence text, int start) {
    int end = start;
    while (end < text.length() && isHorizontalWhitespace(text.charAt(end))) {
      end++;
    }
    return end;
  }

  /**
   * Steps back over the combining marks that end before an offset, so that a letter in
   * decomposed form, such as {@code "e\u0301"}, counts as a letter.
   *
   * @param text The input text.
   * @param end The offset after the last code point to inspect.
   * @return The offset after the last code point before {@code end} that is not a mark.
   */
  private int skipMarksBackward(CharSequence text, int end) {
    while (end > 0) {
      final int codePoint = Character.codePointBefore(text, end);
      if (!isMark(codePoint)) {
        break;
      }
      end -= Character.charCount(codePoint);
    }
    return end;
  }

  /**
   * Steps over the combining marks that start at an offset.
   *
   * @param text The input text.
   * @param start The offset of the first code point to inspect.
   * @return The offset of the first code point at or after {@code start} that is not a
   *         mark, or the text length.
   */
  private int skipMarksForward(CharSequence text, int start) {
    int end = start;
    while (end < text.length()) {
      final int codePoint = Character.codePointAt(text, end);
      if (!isMark(codePoint)) {
        break;
      }
      end += Character.charCount(codePoint);
    }
    return end;
  }

  /**
   * Checks for a combining mark.
   *
   * @param codePoint The code point to check.
   * @return Whether the code point has the general category Mn, Mc or Me.
   */
  private boolean isMark(int codePoint) {
    final int type = Character.getType(codePoint);
    return type == Character.NON_SPACING_MARK
        || type == Character.COMBINING_SPACING_MARK
        || type == Character.ENCLOSING_MARK;
  }

  /**
   * Checks for a forced line break.
   *
   * @param c The character to check.
   * @return Whether the character is in {@link #LINE_BREAKS}.
   */
  private boolean isLineBreak(char c) {
    return LINE_BREAKS.contains(c);
  }

  /**
   * Checks for indentation characters.
   *
   * @param c The character to check.
   * @return Whether the character is Unicode whitespace but not a forced line break.
   */
  private boolean isHorizontalWhitespace(char c) {
    return StringUtil.isUnicodeWhitespace(c) && !isLineBreak(c);
  }
}
