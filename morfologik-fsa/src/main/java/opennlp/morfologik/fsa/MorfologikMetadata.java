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
import java.io.StringReader;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Properties;

import opennlp.morfologik.fsa.MorfologikDictionaryReader.BaseFormEncoding;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.StringUtil;

/**
 * The settings a dictionary's {@code .info} metadata declares for reading its automaton.
 *
 * @param separator The byte separating the form, encoded base and tag fields.
 * @param charset The character encoding of the dictionary bytes.
 * @param encoding The base-form encoder.
 * @param conversion The query token conversion; {@link MorfologikInputConversion#NONE} when
 *                   none is declared.
 */
record MorfologikMetadata(byte separator, Charset charset, BaseFormEncoding encoding,
    MorfologikInputConversion conversion) {

  private static final String KEY_SEPARATOR = "fsa.dict.separator";
  private static final String KEY_ENCODING = "fsa.dict.encoding";
  private static final String KEY_ENCODER = "fsa.dict.encoder";

  /**
   * Reads the UTF-8 {@code .info} properties. A leading byte order mark is skipped.
   *
   * @param info The metadata, referenced by an open {@link InputStream}.
   * @return The settings.
   * @throws InvalidFormatException Thrown if the metadata is not valid UTF-8, a required key is
   *         missing or a value is invalid; the message names the key.
   * @throws IOException Thrown if reading fails.
   */
  static MorfologikMetadata read(InputStream info) throws IOException {
    final String text;
    try {
      text = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(info.readAllBytes()))
          .toString();
    } catch (CharacterCodingException e) {
      throw new InvalidFormatException(".info metadata is not valid UTF-8", e);
    }
    final Properties properties = new Properties();
    properties.load(new StringReader(StringUtil.stripByteOrderMark(text)));

    final String separator = required(properties, KEY_SEPARATOR);
    if (separator.length() != 1) {
      throw new InvalidFormatException(KEY_SEPARATOR + " must be a single character: '"
          + separator + "'");
    }
    final Charset charset = charset(required(properties, KEY_ENCODING));
    final String inputConversion = properties.getProperty(MorfologikInputConversion.PROPERTY);
    return new MorfologikMetadata(separatorByte(separator, charset), charset,
        encoding(required(properties, KEY_ENCODER)), inputConversion == null
            ? MorfologikInputConversion.NONE : MorfologikInputConversion.parse(inputConversion));
  }

  /**
   * Creates the decoder of the dictionary's entries.
   *
   * @return A decoder for this separator, encoder and charset.
   */
  MorfologikEntryDecoder decoder() {
    return new MorfologikEntryDecoder(separator, encoding, charset);
  }

  /**
   * Encodes the metadata separator in the dictionary charset.
   *
   * @param separator The single separator character.
   * @param charset The dictionary encoding.
   * @return The separator byte.
   * @throws InvalidFormatException Thrown if the separator cannot encode as a single byte.
   */
  private static byte separatorByte(String separator, Charset charset)
      throws InvalidFormatException {
    try {
      final ByteBuffer encoded = charset.newEncoder().encode(CharBuffer.wrap(separator));
      if (encoded.remaining() != 1) {
        throw new InvalidFormatException(KEY_SEPARATOR + " must encode as one byte in " + charset);
      }
      return encoded.get();
    } catch (CharacterCodingException e) {
      throw new InvalidFormatException(KEY_SEPARATOR + " cannot be encoded in " + charset, e);
    }
  }

  /**
   * Looks up the declared dictionary charset.
   *
   * @param name The charset name.
   * @return The charset.
   * @throws InvalidFormatException Thrown if the JVM does not support a charset of that name.
   */
  private static Charset charset(String name) throws InvalidFormatException {
    try {
      return Charset.forName(name);
    } catch (IllegalArgumentException e) {
      throw new InvalidFormatException(KEY_ENCODING + " names an unsupported charset: '"
          + name + "'", e);
    }
  }

  /**
   * Parses the declared base-form encoder.
   *
   * @param name The encoder name.
   * @return The encoder.
   * @throws InvalidFormatException Thrown if the name is not an encoder.
   */
  private static BaseFormEncoding encoding(String name) throws InvalidFormatException {
    // Morfologik's DictionaryAttribute parses the encoder after String.trim(), which strips the
    // code points up to U+0020, and matches the ASCII enum names in any case.
    final String trimmed = name.trim();
    final String upper = StringUtil.toUpperCase(trimmed);
    for (final BaseFormEncoding encoding : BaseFormEncoding.values()) {
      if (encoding.name().equals(upper)) {
        return encoding;
      }
    }
    throw new InvalidFormatException(KEY_ENCODER + " must be one of "
        + Arrays.toString(BaseFormEncoding.values()) + ": '" + trimmed + "'");
  }

  /**
   * Looks up a metadata key that the dictionary must declare.
   *
   * @param properties The parsed {@code .info} metadata.
   * @param key        The key to read.
   * @return The declared value.
   * @throws InvalidFormatException Thrown if {@code key} is not declared.
   */
  private static String required(Properties properties, String key)
      throws InvalidFormatException {
    final String value = properties.getProperty(key);
    if (value == null) {
      throw new InvalidFormatException("missing required metadata key: " + key);
    }
    return value;
  }
}
