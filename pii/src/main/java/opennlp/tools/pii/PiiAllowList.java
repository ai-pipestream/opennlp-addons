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
import java.util.Arrays;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Values that are known not to be personal data, such as test card numbers, published
 * support lines or a company's own addresses. {@link AllowListPiiExtractor} drops the
 * mentions a list allows.
 *
 * <p>A mention is allowed when the text it covers, or its
 * {@link PiiMention#normalized() normalized value}, equals a term or matches a whole-value
 * pattern. A glob ({@link #withGlob(String)}) knows {@code *} for any run of characters,
 * {@code ?} for one code point and {@code \x} for a literal {@code x}. A shape
 * ({@link #withShape(String)}) also knows {@code d} for a Unicode digit, {@code a} for a
 * Unicode letter and {@code w} for either, so {@code ddd-dddd} allows every seven-digit
 * number written with a hyphen. No regular expressions are involved.</p>
 *
 * <p>Comparison is case-sensitive unless {@link #ignoringCase()} is used, which lower-cases
 * terms, pattern literals and values code point by code point, independent of the locale.
 * A list applies to every mention type unless {@link #forTypes(String...)} limits it.</p>
 *
 * <p>Instances are immutable and safe to share between threads; each {@code with} method
 * returns a new list.</p>
 *
 * @since 3.0.0
 */
public final class PiiAllowList {

  private final Set<String> terms;
  private final List<PiiPattern> patterns;
  private final Set<String> types;
  private final boolean ignoreCase;

  /**
   * Creates a list from its parts, all of them already copied and folded.
   *
   * @param terms The folded terms.
   * @param patterns The patterns.
   * @param types The types the list applies to; empty for all types.
   * @param ignoreCase {@code true} if terms and patterns compare ignoring case.
   */
  private PiiAllowList(Set<String> terms, List<PiiPattern> patterns, Set<String> types,
      boolean ignoreCase) {
    this.terms = terms;
    this.patterns = patterns;
    this.types = types;
    this.ignoreCase = ignoreCase;
  }

  /**
   * Creates a case-sensitive list of terms that applies to every mention type.
   *
   * @param terms The allowed values. May be empty; must not contain {@code null} or empty
   *              terms.
   * @return The list.
   * @throws IllegalArgumentException Thrown if {@code terms} is {@code null} or contains a
   *         {@code null} or empty term.
   */
  public static PiiAllowList of(String... terms) {
    ParamChecks.requireNonNullArg(terms, "terms");
    return new PiiAllowList(Set.of(), List.of(), Set.of(), false).withTerms(Arrays.asList(terms));
  }

  /**
   * Returns a list that also allows the given terms.
   *
   * @param more The terms to add, for example from {@link PiiTermList#read(java.io.Reader)}.
   *             Must not be {@code null} or contain {@code null} or empty terms.
   * @return The new list.
   * @throws IllegalArgumentException Thrown if {@code more} is {@code null} or contains a
   *         {@code null} or empty term.
   */
  public PiiAllowList withTerms(Collection<String> more) {
    ParamChecks.requireNonNullArg(more, "terms");
    final Set<String> combined = new LinkedHashSet<>(terms);
    for (final String term : more) {
      ParamChecks.requireNonEmpty(term, "term");
      combined.add(fold(term));
    }
    return new PiiAllowList(Set.copyOf(combined), patterns, types, ignoreCase);
  }

  /**
   * Returns a list that also allows values matching a glob.
   *
   * @param glob The glob, matched against the whole value. Must not be {@code null} or
   *             empty or end with an unpaired {@code \}.
   * @return The new list.
   * @throws IllegalArgumentException Thrown if {@code glob} is invalid.
   */
  public PiiAllowList withGlob(String glob) {
    return withPattern(new PiiPattern(glob, false, ignoreCase));
  }

  /**
   * Returns a list that also allows values matching a shape.
   *
   * @param shape The shape, matched against the whole value. Must not be {@code null} or
   *              empty or end with an unpaired {@code \}.
   * @return The new list.
   * @throws IllegalArgumentException Thrown if {@code shape} is invalid.
   */
  public PiiAllowList withShape(String shape) {
    return withPattern(new PiiPattern(shape, true, ignoreCase));
  }

  /**
   * Returns a copy of this list with one more pattern.
   *
   * @param pattern The pattern to add.
   * @return The new list.
   */
  private PiiAllowList withPattern(PiiPattern pattern) {
    final List<PiiPattern> combined = new ArrayList<>(patterns);
    combined.add(pattern);
    return new PiiAllowList(terms, List.copyOf(combined), types, ignoreCase);
  }

  /**
   * Returns a list that compares terms and patterns ignoring case.
   *
   * @return The new list, with its existing and later terms and patterns lower-cased.
   */
  public PiiAllowList ignoringCase() {
    if (ignoreCase) {
      return this;
    }
    final Set<String> folded = new LinkedHashSet<>();
    for (final String term : terms) {
      folded.add(StringUtil.toLowerCase(term));
    }
    final List<PiiPattern> foldedPatterns = new ArrayList<>(patterns.size());
    for (final PiiPattern pattern : patterns) {
      foldedPatterns.add(pattern.ignoringCase());
    }
    return new PiiAllowList(Set.copyOf(folded), List.copyOf(foldedPatterns), types, true);
  }

  /**
   * Returns a list that applies only to mentions of the given types.
   *
   * @param only The mention types, such as {@link PiiMention#TYPE_EMAIL}. Must not be
   *             {@code null} or empty or contain blank types. A repeated type counts once.
   * @return The new list.
   * @throws IllegalArgumentException Thrown if {@code only} is {@code null}, empty, or
   *         contains a {@code null} or blank type.
   */
  public PiiAllowList forTypes(String... only) {
    ParamChecks.requireNonNullArg(only, "types");
    ParamChecks.requireNonEmpty(Arrays.asList(only), "types");
    for (final String type : only) {
      ParamChecks.requireNonBlank(type, "type");
    }
    return new PiiAllowList(terms, patterns, Set.copyOf(Arrays.asList(only)), ignoreCase);
  }

  /**
   * Tests whether this list allows a mention.
   *
   * @param mention The mention. Must not be {@code null}.
   * @param text The text the mention's span refers to. Must not be {@code null} and must
   *             contain the span.
   * @return {@code true} if the mention's type is in scope and its covered text or
   *         normalized value equals a term or matches a pattern.
   * @throws IllegalArgumentException Thrown if {@code mention} or {@code text} is
   *         {@code null}.
   * @throws IndexOutOfBoundsException Thrown if the span lies outside {@code text}.
   */
  public boolean allows(PiiMention mention, CharSequence text) {
    ParamChecks.requireNonNullArg(mention, "mention");
    ParamChecks.requireNonNullArg(text, "text");
    if (!types.isEmpty() && !types.contains(mention.type())) {
      return false;
    }
    final CharSequence covered = text.subSequence(mention.span().getStart(),
        mention.span().getEnd());
    return matches(covered) || matches(mention.normalized());
  }

  /**
   * Tests a value against the terms and then the patterns.
   *
   * @param value The covered text or the normalized value of a mention.
   * @return {@code true} if a term or a pattern matches all of {@code value}.
   */
  private boolean matches(CharSequence value) {
    if (terms.contains(fold(value))) {
      return true;
    }
    for (final PiiPattern pattern : patterns) {
      if (pattern.matches(value)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Folds a value for term lookup.
   *
   * @param value The value.
   * @return The lower-cased value when case is ignored, otherwise the value itself.
   */
  private String fold(CharSequence value) {
    return ignoreCase ? StringUtil.toLowerCase(value) : value.toString();
  }
}
