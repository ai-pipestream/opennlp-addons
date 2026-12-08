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
package opennlp.tools.symboljoiner;

import java.io.Serial;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;

/**
 * Replaces a supported single-symbol input with a fixed English word.
 *
 * <p>Mappings are {@code &} to {@code and}, {@code +} to {@code plus}, {@code @}
 * to {@code at}, {@code %} to {@code percent}, <code>&#167;</code> to {@code section},
 * <code>&#182;</code> to {@code paragraph}, <code>&#176;</code> to {@code degree},
 * <code>&#169;</code> to {@code copyright}, <code>&#174;</code> to {@code registered},
 * and <code>&#8482;</code> to {@code trademark}. The fullwidth and small forms of the
 * first four symbols, such as {@code U+FF06 FULLWIDTH AMPERSAND} and
 * {@code U+FE60 SMALL AMPERSAND}, map to the same words. One presentation selector,
 * {@code U+FE0E} or {@code U+FE0F}, after the symbol is part of it, so the emoji form
 * <code>&#169;</code> {@code U+FE0F} becomes {@code copyright} as well. These are
 * matching conventions, not context-dependent readings of the symbols. Currency symbols
 * are not mapped.</p>
 *
 * <p>The complete input must be one supported symbol. This normalizer does not
 * tokenize or trim: {@code R&D}, {@code TSR}<code>&#174;</code>, {@code (TM)}, and
 * {@code " & "} are unchanged. For a phrase such as {@code Dungeons & Dragons}, tokenize
 * it separately and normalize each token, preserving symbol tokens, or use
 * {@link StandaloneSymbolCharSequenceNormalizer} on the running text.</p>
 *
 * <p>Unchanged input is returned as the supplied object. Matching does not convert the
 * input to a String. The shared instance is stateless and thread-safe.</p>
 *
 * @since 3.0.0
 */
public class SymbolJoinerCharSequenceNormalizer implements CharSequenceNormalizer {

  @Serial
  private static final long serialVersionUID = -6772513786580257420L;

  /** Shared stateless normalizer. */
  private static final SymbolJoinerCharSequenceNormalizer INSTANCE =
      new SymbolJoinerCharSequenceNormalizer();

  /** {@return the shared, stateless instance} */
  public static SymbolJoinerCharSequenceNormalizer getInstance() {
    return INSTANCE;
  }

  /**
   * {@inheritDoc}
   */
  @Override
  public CharSequence normalize(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    if (text.isEmpty()) {
      return text;
    }
    final int codePoint = Character.codePointAt(text, 0);
    final String word = SymbolWords.wordFor(codePoint);
    if (word == null
        || SymbolWords.symbolEnd(text, Character.charCount(codePoint)) != text.length()) {
      return text;
    }
    return word;
  }

  /** {@return the shared instance after deserialization} */
  @Serial
  private Object readResolve() {
    return INSTANCE;
  }
}
