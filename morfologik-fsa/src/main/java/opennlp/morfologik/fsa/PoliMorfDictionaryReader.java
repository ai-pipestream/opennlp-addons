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

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;

import opennlp.tools.lemmatizer.DictionaryLemmatizer;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Builds a {@link DictionaryLemmatizer} from a morphological dictionary laid out as one
 * tab-separated {@code surfaceForm\tlemma\ttag} row per entry.
 *
 * <p>This is the layout published by PoliMorf, the successor grammatical dictionary of Polish
 * (BSD 2-Clause); it is otherwise language-agnostic. A compiled Morfologik {@code .dict} file
 * is read by {@link MorfologikDictionaryReader} or {@link MorfologikDictionary} instead. This
 * reader groups distinct lemmas by form and tag in first-seen order. A byte order mark at the
 * start of the table is skipped. A {@code #} in a lemma is retained, not treated as an
 * alternative separator. Columns after the tag are ignored. Dictionary data is supplied by the
 * caller; none is bundled with OpenNLP.</p>
 *
 * <p>Surface forms are composed to Unicode normalization form NFC and lower-cased with
 * {@link StringUtil#toLowerCase(CharSequence)} for both stored entries and query tokens, so
 * lookup ignores case and normalization. Tags are unchanged and must match the part-of-speech
 * tags supplied for lookup. Invalid character data is rejected on load.</p>
 *
 * <p>This class is stateless, so its methods may be called concurrently.</p>
 *
 * @since 3.0.0
 */
public final class PoliMorfDictionaryReader {

  /** Separates columns in the source table. */
  private static final char FIELD_SEPARATOR = '\t';

  /** The number of columns a non-blank row must carry. */
  private static final int MIN_FIELDS = 3;

  /** Prevents utility-class instantiation. */
  private PoliMorfDictionaryReader() {
  }

  /**
   * Reads a UTF-8 {@code surfaceForm\tlemma\ttag} dictionary into a {@link DictionaryLemmatizer}.
   * The stream is read to its end and not closed.
   *
   * @param dictionary The dictionary referenced by an open {@link InputStream}. Must not be
   *                   {@code null}.
   * @return A {@link DictionaryLemmatizer} over the adapted entries.
   * @throws IllegalArgumentException Thrown if {@code dictionary} is {@code null}.
   * @throws InvalidFormatException Thrown if a line has fewer than three tab-separated fields
   *         or the table has bytes the charset cannot decode; the message names the line.
   * @throws IOException Thrown if reading fails.
   */
  public static DictionaryLemmatizer read(InputStream dictionary) throws IOException {
    return read(dictionary, StandardCharsets.UTF_8);
  }

  /**
   * Reads a {@code surfaceForm\tlemma\ttag} dictionary into a {@link DictionaryLemmatizer}.
   * The stream is read to its end and not closed.
   * Surface forms are composed to NFC and lower-cased, as the returned lemmatizer converts
   * query tokens.
   *
   * @param dictionary The dictionary referenced by an open {@link InputStream}. Must not be
   *                   {@code null}.
   * @param charset    The character encoding of the dictionary. Must not be {@code null}.
   * @return A {@link DictionaryLemmatizer} over the adapted entries.
   * @throws IllegalArgumentException Thrown if {@code dictionary} or {@code charset} is
   *                                  {@code null}.
   * @throws InvalidFormatException Thrown if a line has fewer than three tab-separated fields
   *         or the table has bytes the charset cannot decode; the message names the line.
   * @throws IOException Thrown if reading fails.
   */
  public static DictionaryLemmatizer read(InputStream dictionary, Charset charset)
      throws IOException {
    ParamChecks.requireNonNullArg(dictionary, "dictionary");
    ParamChecks.requireNonNullArg(charset, "charset");

    final LemmatizerEntries entries = new LemmatizerEntries();
    // The caller owns the stream, so the reader over it is not closed.
    final BufferedReader reader =
        new BufferedReader(new InputStreamReader(dictionary, charset.newDecoder()));
    int lineNumber = 0;
    while (true) {
      String line;
      try {
        line = reader.readLine();
      } catch (CharacterCodingException e) {
        // The decoder reads ahead of the line, so the error may lie in a later line.
        throw new InvalidFormatException("PoliMorf table is not valid " + charset
            + " at or after line " + (lineNumber + 1), e);
      }
      if (line == null) {
        break;
      }
      lineNumber++;
      if (lineNumber == 1) {
        line = StringUtil.stripByteOrderMark(line);
      }
      if (StringUtil.isUnicodeBlank(line)) {
        continue;
      }
      final int firstTab = line.indexOf(FIELD_SEPARATOR);
      final int secondTab = firstTab < 0 ? -1 : line.indexOf(FIELD_SEPARATOR, firstTab + 1);
      if (secondTab < 0) {
        throw new InvalidFormatException("PoliMorf line " + lineNumber
            + " has fewer than " + MIN_FIELDS + " tab-separated fields: " + line);
      }
      final int thirdTab = line.indexOf(FIELD_SEPARATOR, secondTab + 1);
      final String form = line.substring(0, firstTab);
      final String lemma = line.substring(firstTab + 1, secondTab);
      final String tag = line.substring(secondTab + 1, thirdTab < 0 ? line.length() : thirdTab);
      entries.add(form, tag, lemma);
    }

    return entries.toLemmatizer(MorfologikInputConversion.NONE);
  }
}
