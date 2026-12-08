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
package opennlp.wordnet;

import java.text.Normalizer;
import java.util.List;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * The lemma folding and space-separated field splitting shared by the WordNet readers, the
 * lookup index and the Morphy exception lists.
 */
final class LemmaFolding {

  /** Not instantiable. */
  private LemmaFolding() {
  }

  /**
   * Converts a written form to the lookup form.
   *
   * <ol>
   *   <li>The form is put in Unicode Normalization Form C, so canonically equivalent spellings
   *   (a precomposed or a combining accent, Hangul syllables or conjoining jamo) fold alike.</li>
   *   <li>Every run of underscores or Unicode {@code White_Space} code points
   *   ({@link StringUtil#splitOnUnicodeWhitespace(CharSequence)}) becomes one space, and leading
   *   and trailing runs are removed, so the underscore some formats store in multiword lemmas,
   *   a no-break space or a tab all match a plain space.</li>
   *   <li>Each code point is lowercased with the locale-independent one-to-one mapping of
   *   {@link StringUtil#toLowerCase(CharSequence)}, which covers every cased script including
   *   the supplementary planes, and the result is put in Form C again, because a lowercase
   *   letter can compose with a following mark that its capital does not.</li>
   * </ol>
   *
   * <p>The mapping is a lowercase mapping, not full case folding: {@code ß} and the final
   * sigma {@code ς} are kept, so an all-capital Greek query ending in {@code Σ} does not match a
   * lemma ending in {@code ς}.</p>
   *
   * @param writtenForm The form as written in a source file or query. Must not be {@code null}.
   * @return The folded form, empty when {@code writtenForm} holds only underscores and
   *     whitespace.
   * @throws IllegalArgumentException Thrown if {@code writtenForm} is {@code null}.
   */
  static String fold(String writtenForm) {
    ParamChecks.requireNonNullArg(writtenForm, "writtenForm");
    final String composed = Normalizer.normalize(writtenForm, Normalizer.Form.NFC);
    final String spaced = String.join(" ",
        StringUtil.splitOnUnicodeWhitespace(composed.replace('_', ' ')));
    return Normalizer.normalize(StringUtil.toLowerCase(spaced), Normalizer.Form.NFC);
  }

  /**
   * Splits a space-separated field list, collapsing runs of spaces. Only the ASCII space
   * separates fields: both callers parse formats whose separator is defined as U+0020, the
   * WNDB exception lists (wndb(5WN)) and the WN-LMF {@code members} IDREFS attribute, whose
   * tabs and line breaks the XML parser already normalized to spaces.
   *
   * @param value The field list. Must not be {@code null}.
   * @return The non-empty fields in order, never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code value} is {@code null}.
   */
  static List<String> splitOnSpaces(String value) {
    ParamChecks.requireNonNullArg(value, "value");
    return List.of(StringUtil.splitNonEmpty(value, ' '));
  }
}
