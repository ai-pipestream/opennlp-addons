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
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.Alignment;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;

/**
 * Replaces each mapped symbol that stands alone in running text with its English word:
 * {@code Dungeons & Dragons} becomes {@code Dungeons and Dragons}.
 *
 * <p>The symbols and words are those of {@link SymbolJoinerCharSequenceNormalizer}. A
 * symbol stands alone when Unicode {@code White_Space} or the edge of the text is on both
 * sides of it, so {@code R&D}, {@code 100%}, {@code TSR}&#174; and a symbol followed by a
 * variation selector are unchanged. Unlike {@link SymbolJoinerCharSequenceNormalizer},
 * which maps an input that is one symbol and nothing else, this normalizer needs no
 * tokenizer and supplies an alignment, so it can run in
 * {@link opennlp.tools.util.normalizer.TextNormalizer.Builder#buildAligned()}. Each
 * inserted word maps back to its symbol.</p>
 *
 * <p>Text without a standalone symbol is returned without copying. The shared instance is
 * stateless and thread-safe.</p>
 *
 * @since 3.0.0
 */
public final class StandaloneSymbolCharSequenceNormalizer implements OffsetAwareNormalizer {

  @Serial
  private static final long serialVersionUID = 4519427263102374188L;

  private static final StandaloneSymbolCharSequenceNormalizer INSTANCE =
      new StandaloneSymbolCharSequenceNormalizer();

  private StandaloneSymbolCharSequenceNormalizer() {
  }

  /** {@return the shared, stateless instance} */
  public static StandaloneSymbolCharSequenceNormalizer getInstance() {
    return INSTANCE;
  }

  /**
   * {@inheritDoc}
   *
   * Returns {@code text} without copying when no symbol stands alone.
   */
  @Override
  public CharSequence normalize(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    StringBuilder out = null;
    int cursor = 0;
    for (int i = 0; i < text.length(); i++) {
      final String word = standaloneWord(text, i);
      if (word != null) {
        if (out == null) {
          out = new StringBuilder(text.length() + 8);
        }
        out.append(text, cursor, i).append(word);
        cursor = i + 1;
      }
    }
    return out == null ? text : out.append(text, cursor, text.length()).toString();
  }

  /**
   * {@inheritDoc}
   *
   * Each inserted word maps back to the symbol it replaces.
   */
  @Override
  public AlignedText normalizeAligned(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final int length = text.length();
    final StringBuilder out = new StringBuilder(length);
    final Alignment.Builder alignment = new Alignment.Builder(length);
    int cursor = 0;
    for (int i = 0; i < length; i++) {
      final String word = standaloneWord(text, i);
      if (word != null) {
        out.append(text, cursor, i).append(word);
        alignment.equal(i - cursor);
        alignment.replace(1, word.length());
        cursor = i + 1;
      }
    }
    out.append(text, cursor, length);
    alignment.equal(length - cursor);
    return new AlignedText(text, out.toString(), alignment.build(length));
  }

  /**
   * Finds the word for a mapped symbol with whitespace or a text edge on both sides.
   *
   * @param text The text.
   * @param at The candidate offset.
   * @return The word, or {@code null} when the character is no standalone symbol.
   */
  private String standaloneWord(CharSequence text, int at) {
    final String word = SymbolWords.wordFor(text.charAt(at));
    if (word == null
        || at > 0 && !StringUtil.isUnicodeWhitespace(text.charAt(at - 1))
        || at + 1 < text.length() && !StringUtil.isUnicodeWhitespace(text.charAt(at + 1))) {
      return null;
    }
    return word;
  }

  /** {@return the shared instance after deserialization} */
  @Serial
  private Object readResolve() {
    return INSTANCE;
  }
}
