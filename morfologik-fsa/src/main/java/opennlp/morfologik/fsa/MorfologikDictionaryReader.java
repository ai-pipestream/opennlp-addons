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
import java.nio.charset.Charset;

import opennlp.tools.lemmatizer.DictionaryLemmatizer;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Builds a {@link DictionaryLemmatizer} from a Morfologik morphological dictionary: an
 * FSA5 or CFSA2 automaton (read by {@link FsaSequenceReader}) whose accepted byte sequences are
 * {@code surfaceForm SEP encodedBase SEP tag}, paired with the {@code .info} metadata that
 * declares the separator byte, the character encoding, and the base-form encoder.
 *
 * <p>This reader adds no third-party dependency. The base form (lemma) is stored relative to the
 * surface form to save space; all four encoders are decoded here. Each is a run of control bytes
 * offset by {@code 'A'} modulo 256, followed by bytes to append:</p>
 * <ul>
 *   <li>{@code NONE}: the encoded bytes are the base form verbatim.</li>
 *   <li>{@code SUFFIX} ({@code K}): drop {@code K} bytes from the end of the form, then append.</li>
 *   <li>{@code PREFIX} ({@code P},{@code K}): drop {@code P} from the front and {@code K} from the
 *       end of the form, then append.</li>
 *   <li>{@code INFIX} ({@code I},{@code L},{@code K}): drop {@code L} bytes at offset {@code I} and
 *       {@code K} from the end of the form, then append.</li>
 * </ul>
 * <p>A removal count of 255 replaces the complete surface form with the appended bytes.
 * An infix position of 255 is an ordinary byte offset. Control bytes may equal the field
 * separator: the separator before the tag is searched after the control bytes, as Morfologik
 * searches it. See the
 * <a href="https://github.com/morfologik/morfologik-stemming/tree/2.2.0/morfologik-stemming/src/main/java/morfologik/stemming">Morfologik encoders</a>
 * for the format.</p>
 *
 * <p>Surface forms are composed to Unicode normalization form NFC and lower-cased with
 * {@link StringUtil#toLowerCase(CharSequence)} for both stored entries and query tokens, so
 * lookup ignores case and normalization. Tags and lemmas retain their decoded contents,
 * including {@code #}, tabs and line breaks. Invalid character data is rejected on load.</p>
 *
 * <p>Loading expands every entry into an in-memory lookup map. Lookup uses that map,
 * not the compressed automaton. Budget heap for the decoded forms, tags and lemmas,
 * including temporary collections during loading; file size alone is not a memory estimate.
 * {@link MorfologikDictionary} looks words up in the automaton instead.</p>
 *
 * <p>Dictionary data is supplied by the caller; none is bundled with OpenNLP. This class is
 * stateless, so its methods may be called concurrently.</p>
 *
 * @since 3.0.0
 */
public final class MorfologikDictionaryReader {

  /** The base-form encoder declared by a dictionary's {@code fsa.dict.encoder}. */
  public enum BaseFormEncoding {

    /** The encoded bytes are the base form verbatim. */
    NONE,

    /** The base form drops trailing bytes of the surface form, then appends the encoded rest. */
    SUFFIX,

    /** As {@link #SUFFIX}, and leading bytes of the surface form are dropped too. */
    PREFIX,

    /** As {@link #SUFFIX}, and a run of bytes inside the surface form is dropped too. */
    INFIX
  }

  private static final String DICTIONARY = "dictionary";

  /** Prevents utility-class instantiation. */
  private MorfologikDictionaryReader() {
  }

  /**
   * Reads a Morfologik dictionary into a {@link DictionaryLemmatizer} using an explicit
   * separator, encoder, and charset. The stream is read to its end and not closed.
   *
   * @param dictionary The FSA5 or CFSA2 automaton, referenced by an open {@link InputStream}.
   *                   Must not be {@code null}.
   * @param separator  The byte separating the form, encoded base, and tag fields.
   * @param encoding   The base-form encoder. Must not be {@code null}.
   * @param charset    The character encoding of the dictionary bytes. Must not be {@code null}.
   * @return A {@link DictionaryLemmatizer} over the decoded entries.
   * @throws IllegalArgumentException Thrown if {@code dictionary}, {@code encoding}, or
   *                                  {@code charset} is {@code null}.
   * @throws InvalidFormatException Thrown if the stream is not a supported FSA automaton, or an
   *         entry has no form separator, incomplete controls, invalid removal ranges or invalid
   *         character data; the message names the entry by its position in stored order.
   * @throws IOException Thrown if reading fails.
   */
  public static DictionaryLemmatizer read(InputStream dictionary, byte separator,
      BaseFormEncoding encoding, Charset charset) throws IOException {
    ParamChecks.requireNonNullArg(dictionary, DICTIONARY);
    ParamChecks.requireNonNullArg(encoding, "encoding");
    ParamChecks.requireNonNullArg(charset, "charset");
    return new MorfologikEntryDecoder(separator, encoding, charset)
        .expand(FsaSequenceReader.read(dictionary)).toLemmatizer(MorfologikInputConversion.NONE);
  }

  /**
   * Reads a Morfologik dictionary into a {@link DictionaryLemmatizer}, taking the separator,
   * charset, and encoder from the dictionary's UTF-8 {@code .info} metadata.
   * The separator character must encode as a single byte in the dictionary charset.
   * Optional {@code fsa.dict.input-conversion} pairs apply in metadata order after
   * lower-casing each query token. Dictionary lookup remains case-insensitive and
   * normalization-insensitive.
   * Tags and lemmas are unchanged. Spelling options do not affect lemmatizer lookup.
   * Neither stream is closed.
   *
   * @param dictionary The FSA5 or CFSA2 automaton, referenced by an open {@link InputStream}.
   *                   Must not be {@code null}.
   * @param info       The {@code .info} metadata properties, referenced by an open
   *                   {@link InputStream}. Must not be {@code null} and must declare
   *                   {@code fsa.dict.separator}, {@code fsa.dict.encoding}, and
   *                   {@code fsa.dict.encoder}.
   * @return A {@link DictionaryLemmatizer} over the decoded entries.
   * @throws IllegalArgumentException Thrown if an argument is {@code null}.
   * @throws InvalidFormatException Thrown if the metadata is not valid UTF-8, misses a required
   *         key or has an invalid value, the dictionary is not a supported FSA automaton, or an
   *         entry does not decode.
   * @throws IOException Thrown if reading fails.
   */
  public static DictionaryLemmatizer read(InputStream dictionary, InputStream info)
      throws IOException {
    ParamChecks.requireNonNullArg(dictionary, DICTIONARY);
    ParamChecks.requireNonNullArg(info, "info");
    final MorfologikMetadata metadata = MorfologikMetadata.read(info);
    return metadata.decoder().expand(FsaSequenceReader.read(dictionary))
        .toLemmatizer(metadata.conversion());
  }
}
