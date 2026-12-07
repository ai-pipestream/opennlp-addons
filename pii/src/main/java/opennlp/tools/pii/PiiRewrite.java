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

package opennlp.tools.pii;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;

import opennlp.tools.document.Annotation;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * Replacement text, label spans and a mapping from original to output offsets.
 *
 * <p>Replacement labels can change text length. Use {@link #mapOffset(int)},
 * {@link #mapSpan(Span)} or {@link #remap(List)} to map original annotations to the
 * output text, and {@link #isExact(Span)} to find spans that mapping widens.
 * {@link Masker} instead preserves text length.</p>
 *
 * <p>A mention that starts or ends between the surrogates of a supplementary character
 * replaces the complete character, and an empty mention inside such a character is
 * inserted before it, so the output contains no unpaired surrogate that the input did
 * not.</p>
 *
 * <p>Produced by {@link Pseudonymizer} and {@link HmacTokenizer}. Instances are immutable
 * and safe to share between threads.</p>
 *
 * @since 3.0.0
 */
public final class PiiRewrite {

  /**
   * A range of the original text to replace and the mention it replaces.
   *
   * @param start The range start, inclusive, on a code point boundary.
   * @param end The range end, exclusive, on a code point boundary.
   * @param mention The mention the range replaces.
   */
  private record Replacement(int start, int end, PiiMention mention) {

    /**
     * Returns the number of UTF-16 units the range covers.
     *
     * @return The range length.
     */
    int length() {
      return end - start;
    }
  }

  private final String text;
  private final List<PiiMention> mentions;
  private final int[] originalStarts;
  private final int[] originalEnds;
  private final int[] rewrittenStarts;
  private final int[] rewrittenEnds;
  private final int[] cumulativeShifts;
  private final int originalLength;

  /**
   * Computes the rewrite of a text, its output mentions and the offset tables.
   *
   * @param source The original text.
   * @param candidates The mentions to replace, in any order.
   * @param labeler Assigns the replacement for a mention.
   * @throws IllegalArgumentException Thrown if a mention is {@code null}, a span lies
   *         outside the text, or the labeler returns {@code null} or an empty label.
   */
  private PiiRewrite(CharSequence source, List<PiiMention> candidates,
      Function<PiiMention, String> labeler) {
    final List<Replacement> ordered = ordered(source, candidates);
    final int count = ordered.size();
    originalStarts = new int[count];
    originalEnds = new int[count];
    rewrittenStarts = new int[count];
    rewrittenEnds = new int[count];
    cumulativeShifts = new int[count];
    final List<PiiMention> labelled = new ArrayList<>(count);
    final StringBuilder rewritten = new StringBuilder(source.length());
    int copied = 0;
    for (int i = 0; i < count; i++) {
      final Replacement replacement = ordered.get(i);
      final int start = replacement.start();
      final int end = replacement.end();
      final String label = labeler.apply(replacement.mention());
      if (label == null || label.isEmpty()) {
        throw new IllegalArgumentException("labeler must not return a null or empty label");
      }
      rewritten.append(source, copied, start);
      originalStarts[i] = start;
      originalEnds[i] = end;
      rewrittenStarts[i] = rewritten.length();
      rewritten.append(label);
      rewrittenEnds[i] = rewritten.length();
      final int previousShift = i == 0 ? 0 : cumulativeShifts[i - 1];
      cumulativeShifts[i] = previousShift
          + (rewrittenEnds[i] - rewrittenStarts[i]) - (end - start);
      labelled.add(new PiiMention(new Span(rewrittenStarts[i], rewrittenEnds[i]),
          replacement.mention().type(), label));
      copied = end;
    }
    rewritten.append(source, copied, source.length());
    text = rewritten.toString();
    mentions = Collections.unmodifiableList(labelled);
    originalLength = source.length();
  }

  /**
   * Replaces each mention with the label assigned by the labeler.
   *
   * @param text The original text. Must not be {@code null}.
   * @param mentions The mentions to replace. Must not be {@code null} or contain
   *                 {@code null}. All spans must be within {@code text}. Order does not
   *                 matter. Of overlapping mentions the longer span is kept; equal lengths
   *                 are decided by {@link PiiTypePriority} and then by the earlier start,
   *                 so an extractor's inner candidates give way to the outer mention.
   * @param labeler Assigns the replacement for a mention. Must not be {@code null} and
   *                must not return {@code null} or an empty label.
   * @return The non-null rewrite result.
   * @throws IllegalArgumentException Thrown if an argument is {@code null}, a mention is
   *         {@code null}, a span lies outside the text, or the labeler returns
   *         {@code null} or an empty label.
   */
  static PiiRewrite replace(CharSequence text, List<PiiMention> mentions,
      Function<PiiMention, String> labeler) {
    ParamChecks.requireNonNullArg(text, "text");
    ParamChecks.requireNonNullArg(mentions, "mentions");
    ParamChecks.requireNonNullArg(labeler, "labeler");
    return new PiiRewrite(text, mentions, labeler);
  }

  /**
   * Validates, copies, and orders mentions for a left-to-right rewrite, dropping every
   * mention that overlaps one kept before it.
   *
   * <p>A replaced range that starts or ends between the surrogates of a supplementary
   * character is extended to the complete character; an empty one moves to the start of
   * the character. Candidates are visited longest range first, then by
   * {@link PiiTypePriority} rank, then by start offset. A candidate that overlaps a range
   * kept before it is dropped, so of overlapping mentions the longer survives, and equal
   * lengths are decided by type rank and then by the earlier start.</p>
   *
   * @param text The source text.
   * @param mentions The mentions to validate and order.
   * @return The surviving replacements sorted by start and then end offset.
   * @throws IllegalArgumentException Thrown if a mention is null or outside the text.
   */
  private List<Replacement> ordered(CharSequence text, List<PiiMention> mentions) {
    final List<Replacement> candidates = new ArrayList<>(mentions.size());
    for (final PiiMention mention : mentions) {
      if (mention == null) {
        throw new IllegalArgumentException("mentions must not contain null");
      }
      if (mention.span().getStart() < 0 || mention.span().getEnd() > text.length()) {
        throw new IllegalArgumentException("span lies outside the text: " + mention.span());
      }
      final int start = Boundaries.codePointStart(text, mention.span().getStart());
      final int end = mention.span().length() == 0
          ? start : Boundaries.codePointEnd(text, mention.span().getEnd());
      candidates.add(new Replacement(start, end, mention));
    }
    candidates.sort(Comparator.<Replacement>comparingInt(replacement -> replacement.length())
        .reversed()
        .thenComparingInt(replacement -> PiiTypePriority.rank(replacement.mention().type()))
        .thenComparingInt(Replacement::start));
    final List<Replacement> ordered = new ArrayList<>(candidates.size());
    // Kept non-empty ranges by start offset; they do not overlap one another.
    final TreeMap<Integer, Integer> kept = new TreeMap<>();
    for (final Replacement candidate : candidates) {
      if (!overlapsKept(candidate, kept)) {
        ordered.add(candidate);
        if (candidate.length() > 0) {
          kept.put(candidate.start(), candidate.end());
        }
      }
    }
    // An empty mention at the start of a longer one is inserted before it.
    ordered.sort(Comparator.comparingInt(Replacement::start)
        .thenComparingInt(Replacement::end));
    return ordered;
  }

  /**
   * Tests whether a candidate shares at least one character with a kept range.
   *
   * <p>Kept ranges do not overlap, so only the kept range that starts last before the
   * candidate ends can share a character with it. Empty candidates are visited after
   * every non-empty one and an empty range shares no character with another empty range,
   * so the kept empty ranges need no entry.</p>
   *
   * @param candidate The candidate range to place.
   * @param kept The non-empty kept ranges, end offsets by start offset.
   * @return {@code true} if {@code candidate} overlaps a kept range.
   */
  private boolean overlapsKept(Replacement candidate, TreeMap<Integer, Integer> kept) {
    final Map.Entry<Integer, Integer> before = kept.lowerEntry(
        candidate.length() == 0 ? candidate.start() : candidate.end());
    return before != null && candidate.start() < before.getValue();
  }

  /**
   * Returns the output text.
   *
   * @return The non-null text with mentions replaced by labels.
   */
  public String text() {
    return text;
  }

  /**
   * Returns replacement labels with output spans, in text order. The
   * {@link PiiMention#normalized() normalized value} is the replacement label.
   * Use this list to build a {@link PiiAnnotator#PII} layer on the output text.
   *
   * @return The non-null, immutable label list.
   */
  public List<PiiMention> mentions() {
    return mentions;
  }

  /**
   * Maps an original-text offset to an output offset.
   *
   * <p>Offsets outside replacements include cumulative length shifts. An offset inside
   * a replacement maps to the label start.</p>
   *
   * @param offset The offset in the original text. Must be between {@code 0} and the
   *               length of the original text.
   * @return The offset in {@link #text()}.
   * @throws IndexOutOfBoundsException Thrown if {@code offset} is outside the original
   *         text.
   */
  public int mapOffset(int offset) {
    return map(offset, true);
  }

  /**
   * Maps an original-text span to an output span.
   *
   * <p>A non-empty span that intersects a replaced value includes the complete label.
   * Offsets outside replacements include cumulative length shifts. An empty span remains
   * empty at the position returned by {@link #mapOffset(int)}.</p>
   *
   * @param span The span in the original text. Must not be {@code null} and must lie
   *             within the original text.
   * @return The non-null matching span of {@link #text()}.
   * @throws IllegalArgumentException Thrown if {@code span} is {@code null}.
   * @throws IndexOutOfBoundsException Thrown if {@code span} lies outside the original
   *         text.
   */
  public Span mapSpan(Span span) {
    ParamChecks.requireNonNullArg(span, "span");
    final int start = map(span.getStart(), true);
    final int end = span.length() == 0 ? start : Math.max(start, map(span.getEnd(), false));
    return new Span(start, end, span.getType(), span.getProb());
  }

  /**
   * Tests whether {@link #mapSpan(Span)} maps a span without widening it.
   *
   * <p>A span is exact when neither of its offsets lies strictly inside a replaced value.
   * A span that starts or ends inside a replacement maps to the complete label, so its
   * mapped span covers text the original did not.</p>
   *
   * @param span The span in the original text. Must not be {@code null} and must lie
   *             within the original text.
   * @return {@code true} if both offsets lie outside or on the edges of every replacement.
   * @throws IllegalArgumentException Thrown if {@code span} is {@code null}.
   * @throws IndexOutOfBoundsException Thrown if {@code span} lies outside the original
   *         text.
   */
  public boolean isExact(Span span) {
    ParamChecks.requireNonNullArg(span, "span");
    return !insideReplacement(span.getStart()) && !insideReplacement(span.getEnd());
  }

  /**
   * Tests whether an offset lies strictly inside a replaced value.
   *
   * @param offset The source offset.
   * @return {@code true} if a replacement starts before and ends after {@code offset}.
   * @throws IndexOutOfBoundsException Thrown if the offset is outside the original text.
   */
  private boolean insideReplacement(int offset) {
    final int preceding = precedingReplacement(offset);
    return preceding >= 0 && offset < originalEnds[preceding];
  }

  /**
   * Maps annotation spans to the output text without changing annotation values.
   *
   * <p>A non-empty annotation that intersects a replacement includes the complete label.
   * Empty annotations are omitted. Values are unchanged, including any text or offsets
   * stored in them. Use {@link #mentions()} to build a PII layer of replacement labels.</p>
   *
   * @param annotations Positional annotations of the original text. The list, annotations
   *                    and their spans must be non-null.
   * @param <T> The annotation value type.
   * @return The non-null list of annotations with mapped spans, in the given order.
   * @throws IllegalArgumentException Thrown if {@code annotations}, an annotation, or an
   *         annotation's span is null.
   * @throws IndexOutOfBoundsException Thrown if an annotation lies outside the original
   *         text.
   */
  public <T> List<Annotation<T>> remap(List<Annotation<T>> annotations) {
    ParamChecks.requireNonNullArg(annotations, "annotations");
    final List<Annotation<T>> mapped = new ArrayList<>(annotations.size());
    for (final Annotation<T> annotation : annotations) {
      if (annotation == null) {
        throw new IllegalArgumentException("annotations must not contain null");
      }
      final Span span = mapSpan(annotation.span());
      if (span.length() > 0) {
        mapped.add(new Annotation<>(span, annotation.value()));
      }
    }
    return mapped;
  }

  /**
   * Maps one source offset, choosing a replacement edge when it falls inside a replaced
   * span.
   *
   * @param offset The source offset.
   * @param towardsStart Whether an interior offset maps to the label start; false selects
   *                     the exclusive end.
   * @return The output offset.
   * @throws IndexOutOfBoundsException Thrown if the offset is outside the original text.
   */
  private int map(int offset, boolean towardsStart) {
    final int preceding = precedingReplacement(offset);
    if (preceding < 0) {
      return offset;
    }
    if (offset < originalEnds[preceding]) {
      return towardsStart ? rewrittenStarts[preceding] : rewrittenEnds[preceding];
    }
    return offset + cumulativeShifts[preceding];
  }

  /**
   * Finds the last replacement that starts before an offset.
   *
   * @param offset The source offset.
   * @return The replacement index, or {@code -1} if none starts before {@code offset}.
   * @throws IndexOutOfBoundsException Thrown if the offset is outside the original text.
   */
  private int precedingReplacement(int offset) {
    if (offset < 0 || offset > originalLength) {
      throw new IndexOutOfBoundsException("offset out of range: " + offset);
    }
    int low = 0;
    int high = originalStarts.length;
    while (low < high) {
      final int middle = (low + high) >>> 1;
      if (originalStarts[middle] < offset) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low - 1;
  }
}
