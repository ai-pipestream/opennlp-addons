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

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.util.ArrayList;
import java.util.List;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;

/**
 * Looks up surface forms directly in a Morfologik FSA5 or CFSA2 automaton, without expanding
 * its entries into a map.
 *
 * <p>A lookup walks the form's bytes and the field separator arc by arc and decodes only the
 * entries of that form, so the heap holds the automaton bytes and nothing per entry. This
 * suits large dictionaries, such as PoliMorf, whose expanded entries
 * {@link MorfologikDictionaryReader} would have to hold in memory.</p>
 *
 * <p>Forms are compared as written, after the {@code fsa.dict.input-conversion} rules of the
 * metadata, if any. {@link MorfologikLemmatizer} adds case fallbacks. A form that holds the
 * separator, or that the dictionary charset cannot encode, has no entries.</p>
 *
 * <p>Instances are immutable, so lookups may run concurrently.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class MorfologikDictionary {

  /** The automaton. */
  private final FsaSequenceReader automaton;

  /** The separator, charset, encoder and input conversion from the metadata. */
  private final MorfologikMetadata metadata;

  /** The decoder of the entries after a form. */
  private final MorfologikEntryDecoder decoder;

  /**
   * Initializes a dictionary.
   *
   * @param automaton The automaton.
   * @param metadata The settings from the metadata.
   */
  private MorfologikDictionary(FsaSequenceReader automaton, MorfologikMetadata metadata) {
    this.automaton = automaton;
    this.metadata = metadata;
    this.decoder = metadata.decoder();
  }

  /**
   * Reads a dictionary and its UTF-8 {@code .info} metadata, which declares
   * {@code fsa.dict.separator}, {@code fsa.dict.encoding} and {@code fsa.dict.encoder}, and
   * may declare {@code fsa.dict.input-conversion}. Neither stream is closed.
   *
   * @param dictionary The FSA5 or CFSA2 automaton, referenced by an open
   *                   {@link InputStream}. Must not be {@code null}.
   * @param info The {@code .info} metadata, referenced by an open {@link InputStream}. Must
   *             not be {@code null}.
   * @return The dictionary.
   * @throws IllegalArgumentException Thrown if an argument is {@code null}.
   * @throws InvalidFormatException Thrown if the metadata is not valid UTF-8, misses a required
   *         key or has an invalid value, or the automaton is not a supported or valid FSA.
   * @throws IOException Thrown if reading fails.
   */
  public static MorfologikDictionary read(InputStream dictionary, InputStream info)
      throws IOException {
    ParamChecks.requireNonNullArg(dictionary, "dictionary");
    ParamChecks.requireNonNullArg(info, "info");
    final MorfologikMetadata metadata = MorfologikMetadata.read(info);
    return new MorfologikDictionary(FsaSequenceReader.read(dictionary), metadata);
  }

  /**
   * Looks up a surface form.
   *
   * @param word The surface form, compared as written. Must not be {@code null}.
   * @return The analyses of the form in the automaton's stored order. Never {@code null};
   *         empty when the dictionary has no entry for the form.
   * @throws IllegalArgumentException Thrown if {@code word} is {@code null}.
   * @throws UncheckedIOException Thrown if an entry of the form does not decode under the
   *         metadata, because its encoded base addresses bytes the form does not have or its
   *         lemma or tag is not valid in the charset. The cause is an
   *         {@link InvalidFormatException} that names the form.
   */
  public List<MorfologikWordData> lookup(CharSequence word) {
    ParamChecks.requireNonNullArg(word, "word");
    final List<MorfologikWordData> results = new ArrayList<>();
    if (word.isEmpty()) {
      return results;
    }
    final String converted = metadata.conversion().apply(word.toString());
    final byte[] form = encode(converted);
    if (form == null || decoder.indexOfSeparator(form, 0) >= 0) {
      return results;
    }
    final byte[] prefix = new byte[form.length + 1];
    System.arraycopy(form, 0, prefix, 0, form.length);
    prefix[form.length] = metadata.separator();
    automaton.forEachSuffix(prefix, suffix -> results.add(decode(converted, form, suffix)));
    return results;
  }

  /**
   * Encodes a form in the dictionary charset.
   *
   * @param form The form.
   * @return The bytes, or {@code null} if the charset cannot encode the form.
   */
  private byte[] encode(String form) {
    try {
      final ByteBuffer bytes = metadata.charset().newEncoder().encode(CharBuffer.wrap(form));
      final byte[] out = new byte[bytes.remaining()];
      bytes.get(out);
      return out;
    } catch (CharacterCodingException e) {
      return null;
    }
  }

  /**
   * Decodes the fields after a form's separator.
   *
   * @param word The form, for the error message.
   * @param form The encoded form.
   * @param suffix The encoded base, then optionally the separator and the tag.
   * @return The analysis.
   * @throws UncheckedIOException Thrown if the entry is malformed.
   */
  private MorfologikWordData decode(String word, byte[] form, byte[] suffix) {
    try {
      return decoder.decode(form, suffix, 0);
    } catch (InvalidFormatException e) {
      throw new UncheckedIOException(new InvalidFormatException(
          "malformed morfologik entry for form " + word + ": " + e.getMessage(), e));
    }
  }
}
