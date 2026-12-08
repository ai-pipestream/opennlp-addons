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
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.tokenize.uax29.ExtendedPictographic;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.CodePointSet;

/**
 * Detects character artifacts with code-point scans and reports source spans.
 *
 * <p>Zero-width findings cover the zero width space, non-joiner and joiner, the word
 * joiner, the zero width no-break space, the soft hyphen, the invisible operators U+2061
 * to U+2064 and the Mongolian vowel separator. A single one of them between letters is
 * left unreported, including when combining marks intervene. A single joiner adjacent to
 * a pictograph or emoji variation selector is also left unreported. Other occurrences and
 * runs of two or more are reported. These rules do not validate orthography.</p>
 *
 * <p>Variation selectors, U+180B to U+180D, U+180F, U+FE00 to U+FE0F and U+E0100 to
 * U+E01EF, are also reported as zero-width: a run of two or more, which no variation
 * sequence has, and a single one with no base, at the start of the text or after white
 * space or a control character. A run of selectors after an emoji can hide data.
 * A single selector after any other character is left unreported; the detector does not
 * check it against the registered variation sequences. A zero-width finding next to
 * another one is joined to it.</p>
 *
 * <p>Mojibake candidates are maximal non-ASCII runs for which Windows-1252 or ISO-8859-1
 * reverse mappings form valid UTF-8. A run that is a single UTF-8 sequence right after a
 * letter or digit must also look like the mojibake of a lower-case word or decode to a
 * character mojibake is usually made of, so a word that ends in an accented letter before
 * a quote or a no-break space, such as {@code JOS\u00C9\u201D}, is not reported. This is a
 * heuristic, not proof of an encoding error. A mojibake finding takes precedence over
 * overlapping character classes; portions of those classes outside the finding remain
 * reported.</p>
 *
 * <p>Unicode tag characters are reported unless they follow U+1F3F4 BLACK FLAG and
 * match the region or subdivision syntax described in
 * <a href="https://www.unicode.org/reports/tr51/#flag-emoji-tag-sequences">UTS #51</a>.
 * The detector checks syntax, not whether CLDR assigns the code.</p>
 *
 * <p>Two types go further and are off unless selected. {@link TextArtifact#TYPE_MOJIBAKE_SEQUENCE}
 * finds UTF-8 sequence images one at a time, in Windows-1252 or MacRoman, so it also
 * finds mojibake next to a character outside the image, with a byte lost to U+FFFD, or
 * read as MacRoman. {@link TextArtifact#TYPE_REPEATED_LINE} reports lines that occur at
 * least three times, or the number given to {@link #withRepeatedLines(int)}, compared
 * with whitespace and digit runs read as one character, such as running headers and page
 * labels.</p>
 *
 * <p>Findings do not overlap. Where they would, the more specific finding keeps its span
 * and the other is cut around it: round-trip mojibake first, then mojibake sequences,
 * then the character classes, zero-width characters and tags, then repeated lines.</p>
 *
 * <p>The default constructor reports every type except the two optional ones; the
 * {@link #CursorArtifactDetector(Set)} constructor selects any subset of the default and
 * optional types.</p>
 *
 * <p>The detector has immutable configuration and no per-call state, and is safe for
 * concurrent use by multiple threads.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class CursorArtifactDetector implements ArtifactDetector {

  private static final Set<String> ALL_TYPES = Set.of(
      TextArtifact.TYPE_REPLACEMENT,
      TextArtifact.TYPE_CONTROL,
      TextArtifact.TYPE_NONCHARACTER,
      TextArtifact.TYPE_UNPAIRED_SURROGATE,
      TextArtifact.TYPE_PRIVATE_USE,
      TextArtifact.TYPE_BIDI_CONTROL,
      TextArtifact.TYPE_ZERO_WIDTH,
      TextArtifact.TYPE_UNICODE_TAG,
      TextArtifact.TYPE_MOJIBAKE);

  private static final Set<String> OPTIONAL_TYPES = Set.of(
      TextArtifact.TYPE_MOJIBAKE_SEQUENCE,
      TextArtifact.TYPE_REPEATED_LINE);

  /** The types found by their own scans rather than the per-code-point class scan. */
  private static final Set<String> SCAN_TYPES = Set.of(
      TextArtifact.TYPE_MOJIBAKE,
      TextArtifact.TYPE_MOJIBAKE_SEQUENCE,
      TextArtifact.TYPE_REPEATED_LINE);

  /** The occurrences that make a line repeated unless configured otherwise. */
  private static final int DEFAULT_REPEATED_LINE_MINIMUM = 3;

  private static final int REPLACEMENT = 0xFFFD;
  private static final int ZERO_WIDTH_JOINER = 0x200D;

  /**
   * The invisible characters resolved by context: soft hyphen, Mongolian vowel separator,
   * zero width space, non-joiner and joiner, word joiner, the invisible operators U+2061 to
   * U+2064, and the zero width no-break space.
   */
  private static final CodePointSet ZERO_WIDTH = CodePointSet.of(0x00AD, 0x180E, 0x200B,
      0x200C, ZERO_WIDTH_JOINER, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF);
  private static final int VARIATION_SELECTOR_16 = 0xFE0F;
  private static final int WAVING_BLACK_FLAG = 0x1F3F4;
  private static final int TAG_OFFSET = 0xE0000;
  private static final int CANCEL_TAG = 0xE007F;
  private static final int ALPHA_REGION_LENGTH = 2;
  private static final int NUMERIC_REGION_LENGTH = 3;
  private static final int MAX_SUBDIVISION_SUFFIX = 4;

  private final Set<String> types;
  private final boolean classesEnabled;
  private final int repeatedLineMinimum;

  /** Initializes a detector that reports every built-in type except the optional ones. */
  public CursorArtifactDetector() {
    this(ALL_TYPES, DEFAULT_REPEATED_LINE_MINIMUM);
  }

  /**
   * Initializes a detector limited to selected artifact types.
   *
   * @param types The types to report, drawn from the {@code TYPE_*} constants on
   *              {@link TextArtifact}, including the optional ones. Must not be
   *              {@code null} or empty and must not contain {@code null} or a type this
   *              detector does not recognize.
   * @throws IllegalArgumentException Thrown if {@code types} is {@code null} or empty,
   *         or contains {@code null} or an unrecognized type.
   */
  public CursorArtifactDetector(Set<String> types) {
    this(types, DEFAULT_REPEATED_LINE_MINIMUM);
  }

  private CursorArtifactDetector(Set<String> types, int repeatedLineMinimum) {
    ParamChecks.requireNonEmpty(types, "types");
    boolean hasClassType = false;
    for (final String type : types) {
      if (type == null) {
        throw new IllegalArgumentException("types must not contain null");
      }
      if (!ALL_TYPES.contains(type) && !OPTIONAL_TYPES.contains(type)) {
        throw new IllegalArgumentException("types contains an unrecognized type: " + type);
      }
      if (!SCAN_TYPES.contains(type)) {
        hasClassType = true;
      }
    }
    this.types = Set.copyOf(types);
    this.repeatedLineMinimum = repeatedLineMinimum;
    classesEnabled = hasClassType;
  }

  /**
   * Returns a detector that also reports {@link TextArtifact#TYPE_MOJIBAKE_SEQUENCE}.
   *
   * @return A detector with the same configuration plus mojibake sequences.
   */
  public CursorArtifactDetector withMojibakeSequences() {
    return new CursorArtifactDetector(with(TextArtifact.TYPE_MOJIBAKE_SEQUENCE),
        repeatedLineMinimum);
  }

  /**
   * Returns a detector that also reports {@link TextArtifact#TYPE_REPEATED_LINE} for lines
   * that occur at least the given number of times.
   *
   * @param minOccurrences The occurrences that make a line repeated. Must be at least 2.
   *                       Three is the default: a line on two pages may be a coincidence,
   *                       a line on three is a header or a footer.
   * @return A detector with the same configuration plus repeated lines.
   * @throws IllegalArgumentException Thrown if {@code minOccurrences} is less than 2.
   */
  public CursorArtifactDetector withRepeatedLines(int minOccurrences) {
    if (minOccurrences < 2) {
      throw new IllegalArgumentException("minOccurrences must be at least 2: " + minOccurrences);
    }
    return new CursorArtifactDetector(with(TextArtifact.TYPE_REPEATED_LINE), minOccurrences);
  }

  /**
   * Adds one type to the configured types.
   *
   * @param type The type to add.
   * @return The configured types plus {@code type}.
   */
  private Set<String> with(String type) {
    final Set<String> added = new HashSet<>(types);
    added.add(type);
    return added;
  }

  /**
   * {@inheritDoc} The reported spans do not overlap.
   */
  @Override
  public List<TextArtifact> detect(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final List<TextArtifact> classes = new ArrayList<>();
    if (classesEnabled) {
      scanClasses(text, classes);
    }
    final List<TextArtifact> mojibake = types.contains(TextArtifact.TYPE_MOJIBAKE)
        ? MojibakeRuns.scan(text, TextArtifact.TYPE_MOJIBAKE) : List.of();
    List<TextArtifact> damage = mojibake;
    if (types.contains(TextArtifact.TYPE_MOJIBAKE_SEQUENCE)) {
      damage = mergeDisjoint(mojibake, MojibakeSequences.scan(text, mojibake,
          TextArtifact.TYPE_MOJIBAKE_SEQUENCE));
    }
    final List<TextArtifact> found = merge(classes, damage);
    if (types.contains(TextArtifact.TYPE_REPEATED_LINE)) {
      return merge(RepeatedLines.scan(text, repeatedLineMinimum,
          TextArtifact.TYPE_REPEATED_LINE), found);
    }
    return found;
  }

  /**
   * One pass emitting maximal runs of the per-code-point classes and the
   * context-resolved zero-width occurrences.
   *
   * @param text The text to scan.
   * @param artifacts The list to add findings to.
   */
  private void scanClasses(CharSequence text, List<TextArtifact> artifacts) {
    final int length = text.length();
    String runType = null;
    int runStart = 0;
    int i = 0;
    while (i < length) {
      final int codePoint = Character.codePointAt(text, i);
      final String type = StringUtil.isUnpairedSurrogate(codePoint)
          ? enabled(TextArtifact.TYPE_UNPAIRED_SURROGATE) : classify(codePoint);
      if (runType != null && !runType.equals(type)) {
        artifacts.add(new TextArtifact(new Span(runStart, i), runType));
        runType = null;
      }
      if (type != null && runType == null) {
        runType = type;
        runStart = i;
      }
      if (type == null && types.contains(TextArtifact.TYPE_ZERO_WIDTH)
          && isZeroWidth(codePoint)) {
        i = flushZeroWidth(text, i, artifacts);
        continue;
      }
      if (type == null && types.contains(TextArtifact.TYPE_ZERO_WIDTH)
          && isVariationSelector(codePoint)) {
        i = flushVariationSelectors(text, i, artifacts);
        continue;
      }
      if (type == null && types.contains(TextArtifact.TYPE_UNICODE_TAG)
          && isUnicodeTag(codePoint)) {
        i = flushUnicodeTags(text, i, artifacts);
        continue;
      }
      i += Character.charCount(codePoint);
    }
    if (runType != null) {
      artifacts.add(new TextArtifact(new Span(runStart, length), runType));
    }
  }

  /**
   * Classifies one code point, ignoring context.
   *
   * @param codePoint The code point.
   * @return The artifact type, or {@code null} for an ordinary code point. Zero-width
   *         characters classify as {@code null} here because they are context-resolved.
   */
  private String classify(int codePoint) {
    if (codePoint == REPLACEMENT) {
      return enabled(TextArtifact.TYPE_REPLACEMENT);
    }
    if ((codePoint < 0x20 || (codePoint >= 0x7F && codePoint <= 0x9F))
        && !StringUtil.isUnicodeWhitespace(codePoint)) {
      return enabled(TextArtifact.TYPE_CONTROL);
    }
    if ((codePoint >= 0xFDD0 && codePoint <= 0xFDEF) || (codePoint & 0xFFFE) == 0xFFFE) {
      return enabled(TextArtifact.TYPE_NONCHARACTER);
    }
    if ((codePoint >= 0xE000 && codePoint <= 0xF8FF)
        || (codePoint >= 0xF0000 && codePoint <= 0xFFFFD)
        || (codePoint >= 0x100000 && codePoint <= 0x10FFFD)) {
      return enabled(TextArtifact.TYPE_PRIVATE_USE);
    }
    if ((codePoint >= 0x202A && codePoint <= 0x202E)
        || (codePoint >= 0x2066 && codePoint <= 0x2069)
        || codePoint == 0x200E || codePoint == 0x200F || codePoint == 0x061C) {
      return enabled(TextArtifact.TYPE_BIDI_CONTROL);
    }
    return null;
  }

  /**
   * Applies the configured type filter to one classified type.
   *
   * @param type The built-in type.
   * @return The type when enabled, otherwise {@code null}.
   */
  private String enabled(String type) {
    return types.contains(type) ? type : null;
  }

  /**
   * Whether the code point is one of the invisible characters resolved by context.
   *
   * @param codePoint The code point.
   * @return {@code true} for the zero-width characters this detector resolves.
   */
  private boolean isZeroWidth(int codePoint) {
    return ZERO_WIDTH.contains(codePoint);
  }

  /**
   * Whether the code point is a variation selector.
   *
   * @param codePoint The code point.
   * @return {@code true} for the Mongolian free variation selectors U+180B to U+180D and
   *         U+180F, and for U+FE00 to U+FE0F and U+E0100 to U+E01EF.
   */
  private boolean isVariationSelector(int codePoint) {
    return (codePoint >= 0x180B && codePoint <= 0x180D) || codePoint == 0x180F
        || (codePoint >= 0xFE00 && codePoint <= VARIATION_SELECTOR_16)
        || (codePoint >= 0xE0100 && codePoint <= 0xE01EF);
  }

  /**
   * Resolves a maximal run of variation selectors. A run of two or more is reported, and
   * so is a single selector at the start of the text or after white space or a control
   * character.
   *
   * @param text The text.
   * @param start The index of the first variation selector.
   * @param artifacts The list to add a finding to, when the run is one.
   * @return The index of the first character after the run.
   */
  private int flushVariationSelectors(CharSequence text, int start,
      List<TextArtifact> artifacts) {
    int end = start;
    int count = 0;
    while (end < text.length()) {
      final int codePoint = Character.codePointAt(text, end);
      if (!isVariationSelector(codePoint)) {
        break;
      }
      count++;
      end += Character.charCount(codePoint);
    }
    final int base = before(text, start);
    if (count >= 2 || base < 0 || StringUtil.isUnicodeWhitespace(base)
        || Character.getType(base) == Character.CONTROL) {
      addZeroWidth(artifacts, start, end);
    }
    return end;
  }

  /**
   * Adds a zero-width finding, joining it to a zero-width finding that ends where it
   * starts.
   *
   * @param artifacts The findings so far.
   * @param start The start of the finding.
   * @param end The end of the finding.
   */
  private void addZeroWidth(List<TextArtifact> artifacts, int start, int end) {
    final int last = artifacts.size() - 1;
    if (last >= 0 && artifacts.get(last).span().getEnd() == start
        && TextArtifact.TYPE_ZERO_WIDTH.equals(artifacts.get(last).type())) {
      artifacts.set(last, new TextArtifact(new Span(artifacts.get(last).span().getStart(), end),
          TextArtifact.TYPE_ZERO_WIDTH));
    } else {
      artifacts.add(new TextArtifact(new Span(start, end), TextArtifact.TYPE_ZERO_WIDTH));
    }
  }

  /**
   * Whether a code point belongs to the Unicode Tags block.
   *
   * @param codePoint The code point.
   * @return {@code true} from U+E0000 through U+E007F.
   */
  private boolean isUnicodeTag(int codePoint) {
    return codePoint >= TAG_OFFSET && codePoint <= CANCEL_TAG;
  }

  /**
   * Resolves a maximal Unicode tag run, omitting runs with flag syntax.
   *
   * @param text The text.
   * @param start The first tag character.
   * @param artifacts The list to add a finding to.
   * @return The first index after the tag run.
   */
  private int flushUnicodeTags(CharSequence text, int start,
      List<TextArtifact> artifacts) {
    int end = start;
    while (end < text.length()) {
      final int codePoint = Character.codePointAt(text, end);
      if (!isUnicodeTag(codePoint)) {
        break;
      }
      end += Character.charCount(codePoint);
    }
    if (!isEmojiTagFlag(text, start, end)) {
      artifacts.add(new TextArtifact(new Span(start, end), TextArtifact.TYPE_UNICODE_TAG));
    }
    return end;
  }

  /**
   * Tests a terminated black-flag tag run against region and subdivision syntax from
   * <a href="https://www.unicode.org/reports/tr51/#flag-emoji-tag-sequences">UTS #51</a>
   * and <a href="https://www.unicode.org/reports/tr35/#unicode_subdivision_id">UTS #35</a>.
   *
   * @param text The source text.
   * @param start The first tag character.
   * @param end The first index after the tag run.
   * @return {@code true} for matching syntax. Assigned CLDR codes are not checked.
   */
  private boolean isEmojiTagFlag(CharSequence text, int start, int end) {
    if (before(text, start) != WAVING_BLACK_FLAG) {
      return false;
    }
    int i = start;
    int count = 0;
    boolean alphaRegion = true;
    boolean numericRegion = true;
    while (i < end) {
      final int codePoint = Character.codePointAt(text, i);
      i += Character.charCount(codePoint);
      if (codePoint == CANCEL_TAG) {
        return i == end
            && ((alphaRegion && count > ALPHA_REGION_LENGTH
                && count <= ALPHA_REGION_LENGTH + MAX_SUBDIVISION_SUFFIX)
            || (numericRegion && count >= NUMERIC_REGION_LENGTH
                && count <= NUMERIC_REGION_LENGTH + MAX_SUBDIVISION_SUFFIX));
      }
      final int ascii = codePoint - TAG_OFFSET;
      final boolean letter = ascii >= 'a' && ascii <= 'z';
      final boolean digit = ascii >= '0' && ascii <= '9';
      if (!letter && !digit) {
        return false;
      }
      if (count < ALPHA_REGION_LENGTH) {
        alphaRegion &= letter;
      }
      if (count < NUMERIC_REGION_LENGTH) {
        numericRegion &= digit;
      }
      count++;
      if (count > NUMERIC_REGION_LENGTH + MAX_SUBDIVISION_SUFFIX) {
        return false;
      }
    }
    return false;
  }

  /**
   * Resolves a maximal zero-width run. Repeated zero-width characters are reported.
   * A single occurrence is omitted in a letter context, allowing combining marks,
   * or when a joiner is adjacent to a pictograph or emoji variation selector.
   *
   * @param text The text.
   * @param start The index of the first zero-width character.
   * @param artifacts The list to add a finding to, when the run is one.
   * @return The index of the first character after the run.
   */
  private int flushZeroWidth(CharSequence text, int start, List<TextArtifact> artifacts) {
    final int length = text.length();
    int end = start;
    int count = 0;
    int only = -1;
    while (end < length) {
      final int codePoint = Character.codePointAt(text, end);
      if (!isZeroWidth(codePoint)) {
        break;
      }
      only = codePoint;
      count++;
      end += Character.charCount(codePoint);
    }
    if (count >= 2) {
      addZeroWidth(artifacts, start, end);
      return end;
    }
    final int previous = before(text, start);
    final int next = end < length ? Character.codePointAt(text, end) : -1;
    if (only == ZERO_WIDTH_JOINER && (isEmojiContext(previous) || isEmojiContext(next))) {
      return end;
    }
    if (hasLetterBefore(text, start) && hasLetterAfter(text, end)) {
      return end;
    }
    addZeroWidth(artifacts, start, end);
    return end;
  }

  /**
   * Looks for a preceding letter across combining marks.
   *
   * @param text The source text.
   * @param index The exclusive end of the preceding text.
   * @return {@code true} when the first non-mark code point is a letter.
   */
  private boolean hasLetterBefore(CharSequence text, int index) {
    int i = index;
    while (i > 0) {
      final int codePoint = Character.codePointBefore(text, i);
      if (!isMark(codePoint)) {
        return Character.isLetter(codePoint);
      }
      i -= Character.charCount(codePoint);
    }
    return false;
  }

  /**
   * Looks for a following letter across combining marks.
   *
   * @param text The source text.
   * @param index The start of the following text.
   * @return {@code true} when the first non-mark code point is a letter.
   */
  private boolean hasLetterAfter(CharSequence text, int index) {
    int i = index;
    while (i < text.length()) {
      final int codePoint = Character.codePointAt(text, i);
      if (!isMark(codePoint)) {
        return Character.isLetter(codePoint);
      }
      i += Character.charCount(codePoint);
    }
    return false;
  }

  /**
   * Tests the Unicode general categories for combining marks.
   *
   * @param codePoint The code point.
   * @return {@code true} for a nonspacing, spacing combining, or enclosing mark.
   */
  private boolean isMark(int codePoint) {
    final int type = Character.getType(codePoint);
    return type == Character.NON_SPACING_MARK || type == Character.COMBINING_SPACING_MARK
        || type == Character.ENCLOSING_MARK;
  }

  /**
   * Tests a neighboring code point for the emoji-context exception.
   *
   * @param neighbor The neighboring code point, or a negative value when absent.
   * @return {@code true} if the neighbor is extended pictographic or the emoji
   *         variation selector.
   */
  private boolean isEmojiContext(int neighbor) {
    return neighbor >= 0
        && (ExtendedPictographic.is(neighbor) || neighbor == VARIATION_SELECTOR_16);
  }

  /**
   * Reads the code point ending at an index.
   *
   * @param text The text.
   * @param index The exclusive end index.
   * @return The code point before {@code index}, or -1 at the text start.
   */
  private int before(CharSequence text, int index) {
    return index > 0 ? Character.codePointBefore(text, index) : -1;
  }

  /**
   * Merges two ordered lists whose findings do not overlap each other.
   *
   * @param first The first ordered findings.
   * @param second The second ordered findings, disjoint from {@code first}.
   * @return The ordered findings of both lists.
   */
  private List<TextArtifact> mergeDisjoint(List<TextArtifact> first,
      List<TextArtifact> second) {
    final List<TextArtifact> merged = new ArrayList<>(first.size() + second.size());
    int f = 0;
    int s = 0;
    while (f < first.size() && s < second.size()) {
      if (second.get(s).span().getStart() < first.get(f).span().getStart()) {
        merged.add(second.get(s++));
      } else {
        merged.add(first.get(f++));
      }
    }
    merged.addAll(first.subList(f, first.size()));
    merged.addAll(second.subList(s, second.size()));
    return merged;
  }

  /**
   * Lays ordered findings over ordered base findings, prioritizing the top findings on
   * overlap. Base spans extending beyond a top span are retained as separate findings.
   *
   * @param classes The ordered base findings, such as the per-code-point classes.
   * @param mojibake The ordered top findings, such as mojibake.
   * @return The ordered, non-overlapping findings.
   */
  private List<TextArtifact> merge(List<TextArtifact> classes,
      List<TextArtifact> mojibake) {
    if (mojibake.isEmpty()) {
      return classes;
    }
    if (classes.isEmpty()) {
      return mojibake;
    }
    final List<TextArtifact> merged = new ArrayList<>(classes.size() + mojibake.size());
    int c = 0;
    int m = 0;
    TextArtifact classified = classes.get(c);
    while (c < classes.size() && m < mojibake.size()) {
      final TextArtifact damaged = mojibake.get(m);
      if (classified.span().getEnd() <= damaged.span().getStart()) {
        merged.add(classified);
        c++;
        if (c < classes.size()) {
          classified = classes.get(c);
        }
      } else if (damaged.span().getEnd() <= classified.span().getStart()) {
        merged.add(damaged);
        m++;
      } else {
        if (classified.span().getStart() < damaged.span().getStart()) {
          merged.add(new TextArtifact(new Span(classified.span().getStart(),
              damaged.span().getStart()), classified.type()));
        }
        merged.add(damaged);
        m++;
        final int damageEnd = damaged.span().getEnd();
        while (c < classes.size() && classified.span().getStart() < damageEnd) {
          if (classified.span().getEnd() > damageEnd) {
            classified = new TextArtifact(new Span(damageEnd, classified.span().getEnd()),
                classified.type());
            break;
          }
          c++;
          if (c < classes.size()) {
            classified = classes.get(c);
          }
        }
      }
    }
    if (c < classes.size()) {
      merged.add(classified);
      merged.addAll(classes.subList(c + 1, classes.size()));
    }
    merged.addAll(mojibake.subList(m, mojibake.size()));
    return merged;
  }
}
