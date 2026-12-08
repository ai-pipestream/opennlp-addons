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

package opennlp.morfologik.fsa;

import java.io.UncheckedIOException;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.lemmatizer.Lemmatizer;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * A {@link Lemmatizer} that looks tokens up in a {@link MorfologikDictionary}.
 *
 * <p>A token is looked up as written, then lower-cased, then lower-cased with its first code
 * point in title case, so {@code MICE} finds the form {@code mice} and {@code warszawy}
 * finds the form {@code Warszawy}. Then the same three forms of the token composed to
 * Unicode normalization form NFC are tried, so {@code Häuser} spelled with U+0308 COMBINING
 * DIAERESIS finds the form spelled with U+00E4. The first
 * of these forms with an entry for the tag gives the lemmas. Case mapping works on code points
 * and is locale independent. A token without a lemma gets {@value #UNKNOWN}, as
 * {@code DictionaryLemmatizer} gives it.</p>
 *
 * <p>{@link #lemmas(String)} lists the lemmas of a word under every tag, for pipelines without
 * part-of-speech tags.</p>
 *
 * <p>Instances are immutable, so calls may run concurrently.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class MorfologikLemmatizer implements Lemmatizer {

  /** The lemma given to a token the dictionary has no lemma for. */
  public static final String UNKNOWN = "O";

  private static final String TOKS = "toks";
  private static final String TAGS = "tags";

  /** The dictionary. */
  private final MorfologikDictionary dictionary;

  /**
   * Initializes a lemmatizer.
   *
   * @param dictionary The dictionary. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code dictionary} is {@code null}.
   */
  public MorfologikLemmatizer(MorfologikDictionary dictionary) {
    ParamChecks.requireNonNullArg(dictionary, "dictionary");
    this.dictionary = dictionary;
  }

  /**
   * {@inheritDoc}
   *
   * @return The first lemma of each token under its tag, or {@value #UNKNOWN}.
   * @throws IllegalArgumentException Thrown if an array is {@code null}, holds {@code null},
   *         or the arrays differ in length.
   * @throws UncheckedIOException Thrown if an entry of a token does not decode, as
   *         {@link MorfologikDictionary#lookup(CharSequence)} reports it.
   */
  @Override
  public String[] lemmatize(String[] toks, String[] tags) {
    ParamChecks.requireNonNullArg(toks, TOKS);
    ParamChecks.requireNonNullArg(tags, TAGS);
    requireSameLength(toks.length, tags.length);
    final String[] lemmas = new String[toks.length];
    for (int i = 0; i < toks.length; i++) {
      final List<String> all = lemmas(element(toks[i], TOKS, i), element(tags[i], TAGS, i));
      lemmas[i] = all.isEmpty() ? UNKNOWN : all.get(0);
    }
    return lemmas;
  }

  /**
   * {@inheritDoc}
   *
   * @return The distinct lemmas of each token under its tag, or a list holding only
   *         {@value #UNKNOWN}.
   * @throws IllegalArgumentException Thrown if a list is {@code null}, holds {@code null}, or
   *         the lists differ in length.
   * @throws UncheckedIOException Thrown if an entry of a token does not decode, as
   *         {@link MorfologikDictionary#lookup(CharSequence)} reports it.
   */
  @Override
  public List<List<String>> lemmatize(List<String> toks, List<String> tags) {
    ParamChecks.requireNonNullArg(toks, TOKS);
    ParamChecks.requireNonNullArg(tags, TAGS);
    requireSameLength(toks.size(), tags.size());
    final List<List<String>> lemmas = new ArrayList<>(toks.size());
    for (int i = 0; i < toks.size(); i++) {
      final List<String> all =
          lemmas(element(toks.get(i), TOKS, i), element(tags.get(i), TAGS, i));
      lemmas.add(all.isEmpty() ? List.of(UNKNOWN) : all);
    }
    return lemmas;
  }

  /**
   * Lists the lemmas of a word under every tag.
   *
   * @param word The word. Must not be {@code null}.
   * @return The distinct lemmas in the dictionary's stored order. Never {@code null}; empty
   *         when the dictionary has no entry for the word.
   * @throws IllegalArgumentException Thrown if {@code word} is {@code null}.
   * @throws UncheckedIOException Thrown if an entry of the word does not decode, as
   *         {@link MorfologikDictionary#lookup(CharSequence)} reports it.
   */
  public List<String> lemmas(String word) {
    ParamChecks.requireNonNullArg(word, "word");
    return lemmas(word, null);
  }

  /**
   * Lists the lemmas of the first case variant of a word with an entry.
   *
   * @param word The word.
   * @param tag The tag the entries must have, or {@code null} for any tag.
   * @return The distinct lemmas, possibly empty.
   */
  private List<String> lemmas(String word, String tag) {
    for (final String form : forms(word)) {
      final Set<String> lemmas = new LinkedHashSet<>();
      for (final MorfologikWordData data : dictionary.lookup(form)) {
        if (tag == null || tag.equals(data.tag())) {
          lemmas.add(data.lemma());
        }
      }
      if (!lemmas.isEmpty()) {
        return List.copyOf(lemmas);
      }
    }
    return List.of();
  }

  /**
   * Lists the forms a word is looked up as.
   *
   * @param word The word.
   * @return The case variants of the word, then those of its NFC composition, without repeats.
   */
  private Set<String> forms(String word) {
    final Set<String> forms = new LinkedHashSet<>();
    addCaseVariants(word, forms);
    addCaseVariants(Normalizer.normalize(word, Normalizer.Form.NFC), forms);
    return forms;
  }

  /**
   * Adds a word, its lower-case form and that form with a title-case first code point.
   *
   * @param word The word.
   * @param forms The forms to add to.
   */
  private void addCaseVariants(String word, Set<String> forms) {
    forms.add(word);
    final String lower = StringUtil.toLowerCase(word);
    forms.add(lower);
    if (!lower.isEmpty()) {
      final int first = lower.codePointAt(0);
      forms.add(new StringBuilder(lower.length())
          .appendCodePoint(Character.toTitleCase(first))
          .append(lower, Character.charCount(first), lower.length()).toString());
    }
  }

  /**
   * Rejects arrays or lists of different lengths.
   *
   * @param toks The token count.
   * @param tags The tag count.
   * @throws IllegalArgumentException Thrown if the counts differ.
   */
  private void requireSameLength(int toks, int tags) {
    if (toks != tags) {
      throw new IllegalArgumentException(
          TOKS + " and " + TAGS + " must have the same length: " + toks + " != " + tags);
    }
  }

  /**
   * Rejects a {@code null} element.
   *
   * @param value The element.
   * @param name The array or list name.
   * @param index The element index.
   * @return {@code value}.
   * @throws IllegalArgumentException Thrown if {@code value} is {@code null}.
   */
  private String element(String value, String name, int index) {
    if (value == null) {
      throw new IllegalArgumentException(name + "[" + index + "] must not be null");
    }
    return value;
  }
}
