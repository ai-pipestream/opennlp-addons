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
import java.util.Properties;

import opennlp.morfologik.fsa.MorfologikDictionaryReader.BaseFormEncoding;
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
   * @throws IllegalArgumentException Thrown if a required key is missing or a value is
   *         invalid.
   * @throws IOException Thrown on IO errors or invalid UTF-8 metadata.
   */
  static MorfologikMetadata read(InputStream info) throws IOException {
    final String text = StandardCharsets.UTF_8.newDecoder()
        .decode(ByteBuffer.wrap(info.readAllBytes())).toString();
    final Properties properties = new Properties();
    properties.load(new StringReader(StringUtil.stripByteOrderMark(text)));

    final String separator = required(properties, KEY_SEPARATOR);
    if (separator.length() != 1) {
      throw new IllegalArgumentException(KEY_SEPARATOR + " must be a single character");
    }
    final Charset charset = Charset.forName(required(properties, KEY_ENCODING));
    final BaseFormEncoding encoding =
        // The encoder is an ASCII enum name from the .info properties format, as in Morfologik.
        BaseFormEncoding.valueOf(StringUtil.toUpperCase(required(properties, KEY_ENCODER).trim()));
    final String inputConversion = properties.getProperty(MorfologikInputConversion.PROPERTY);
    final MorfologikInputConversion conversion = inputConversion == null
        ? MorfologikInputConversion.NONE : MorfologikInputConversion.parse(inputConversion);
    return new MorfologikMetadata(separatorByte(separator, charset), charset, encoding,
        conversion);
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
   * @throws IllegalArgumentException Thrown if the separator cannot encode as a single byte.
   */
  private static byte separatorByte(String separator, Charset charset) {
    try {
      final ByteBuffer encoded = charset.newEncoder().encode(CharBuffer.wrap(separator));
      if (encoded.remaining() != 1) {
        throw new IllegalArgumentException(KEY_SEPARATOR + " must encode as one byte in " + charset);
      }
      return encoded.get();
    } catch (CharacterCodingException e) {
      throw new IllegalArgumentException(KEY_SEPARATOR + " cannot be encoded in " + charset, e);
    }
  }

  /**
   * Looks up a metadata key that the dictionary must declare.
   *
   * @param properties The parsed {@code .info} metadata.
   * @param key        The key to read.
   * @return The declared value.
   * @throws IllegalArgumentException Thrown if {@code key} is not declared.
   */
  private static String required(Properties properties, String key) {
    final String value = properties.getProperty(key);
    if (value == null) {
      throw new IllegalArgumentException("missing required metadata key: " + key);
    }
    return value;
  }
}
