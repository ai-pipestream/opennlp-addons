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
 * <p>The symbols and words are those of {@link SymbolJoinerCharSequenceNormalizer},
 * including one presentation selector ({@code U+FE0E} or {@code U+FE0F}) after the symbol.
 * A symbol stands alone when a character with the Unicode {@code White_Space} property, or
 * the edge of the text, is on both sides of it, so {@code R&D}, {@code 100%},
 * {@code TSR}<code>&#174;</code> and a symbol with a combining mark are unchanged. Characters
 * without that property, such as {@code U+200B ZERO WIDTH SPACE}, do not separate a symbol.
 * Unlike {@link SymbolJoinerCharSequenceNormalizer}, which maps an input that is one symbol
 * and nothing else, this normalizer needs no tokenizer and supplies an alignment, so it can
 * run in {@link opennlp.tools.util.normalizer.TextNormalizer.Builder#buildAligned()}. Each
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
    final StringBuilder out = replace(text, null);
    return out == null ? text : out.toString();
  }

  /**
   * {@inheritDoc}
   *
   * Each inserted word maps back to the symbol it replaces.
   */
  @Override
  public AlignedText normalizeAligned(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final Alignment.Builder alignment = new Alignment.Builder(text.length());
    final StringBuilder out = replace(text, alignment);
    return new AlignedText(text, out == null ? text.toString() : out.toString(),
        alignment.build(text.length()));
  }

  /**
   * Replaces each standalone symbol with its word.
   *
   * @param text The text.
   * @param alignment Receives the edits, or {@code null} when no alignment is needed.
   * @return The replaced text, or {@code null} when no symbol stands alone.
   */
  private StringBuilder replace(CharSequence text, Alignment.Builder alignment) {
    final int length = text.length();
    StringBuilder out = null;
    int cursor = 0;
    int i = 0;
    while (i < length) {
      final int codePoint = Character.codePointAt(text, i);
      final int next = i + Character.charCount(codePoint);
      final String word = SymbolWords.wordFor(codePoint);
      if (word == null) {
        i = next;
        continue;
      }
      final int end = SymbolWords.symbolEnd(text, next);
      if (standsAlone(text, i, end)) {
        if (out == null) {
          out = new StringBuilder(length + 16);
        }
        out.append(text, cursor, i).append(word);
        if (alignment != null) {
          alignment.equal(i - cursor);
          alignment.replace(end - i, word.length());
        }
        cursor = end;
      }
      i = end;
    }
    if (alignment != null) {
      alignment.equal(length - cursor);
    }
    return out == null ? null : out.append(text, cursor, length);
  }

  /**
   * Tests whether whitespace or the edge of the text is on both sides of a symbol.
   *
   * @param text The text.
   * @param start The offset of the symbol.
   * @param end The offset after the symbol.
   * @return {@code true} when the symbol stands alone.
   */
  private boolean standsAlone(CharSequence text, int start, int end) {
    return (start == 0 || StringUtil.isUnicodeWhitespace(Character.codePointBefore(text, start)))
        && (end == text.length()
            || StringUtil.isUnicodeWhitespace(Character.codePointAt(text, end)));
  }

  /** {@return the shared instance after deserialization} */
  @Serial
  private Object readResolve() {
    return INSTANCE;
  }
}
