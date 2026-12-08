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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.morfologik.fsa.MorfologikDictionaryReader.BaseFormEncoding;
import opennlp.tools.lemmatizer.DictionaryLemmatizer;
import opennlp.tools.util.InvalidFormatException;

/** Checks metadata character encodings and invalid dictionary text. */
class MorfologikMetadataTest {

  /**
   * Supplies Unicode and escaped separator properties in supported single-byte encodings.
   *
   * @return Separator cases for both automaton formats.
   */
  private static Stream<Arguments> separators() {
    return Stream.of(
        Arguments.of("UTF-8", "+", "+"),
        Arguments.of("ISO-8859-1", "é", "é"),
        Arguments.of("ISO-8859-1", "é", "\\u00e9"),
        Arguments.of("windows-1252", "€", "€"),
        Arguments.of("windows-1252", "€", "\\u20ac"),
        Arguments.of("windows-1250", "Ł", "Ł"),
        Arguments.of("windows-1251", "Я", "Я"),
        Arguments.of("UTF-8", "\t", "\\t"),
        Arguments.of("UTF-8", "\n", "\\n"),
        Arguments.of("UTF-8", "\0", "\\u0000"),
        Arguments.of("UTF-8", "\\", "\\\\"))
        .flatMap(args -> Stream.of(false, true).map(cfsa ->
            Arguments.of(args.get()[0], args.get()[1], args.get()[2], cfsa)));
  }

  /**
   * UTF-8 metadata names a character encoded in the dictionary's charset.
   *
   * @param charsetName The dictionary charset.
   * @param separator The separator character.
   * @param property The Unicode or escaped property value.
   * @param cfsa Whether to use CFSA2 instead of FSA5.
   * @throws IOException If loading fails.
   */
  @ParameterizedTest
  @MethodSource("separators")
  void testSeparatorEncoding(String charsetName, String separator, String property, boolean cfsa)
      throws IOException {
    final Charset charset = Charset.forName(charsetName);
    final byte[] sequence = ("word" + separator + "lemma" + separator + "NN").getBytes(charset);
    final DictionaryLemmatizer dictionary = MorfologikDictionaryReader.read(
        automaton(sequence, cfsa), info(charsetName, property));
    Assertions.assertEquals(List.of(List.of("lemma")),
        dictionary.lemmatize(List.of("word"), List.of("NN")));
  }

  /**
   * Supplies separator definitions that are not one character or cannot encode as a single byte.
   *
   * @return Invalid separator cases with the expected message.
   */
  private static Stream<Arguments> invalidSeparators() {
    final String oneByte = "fsa.dict.separator must encode as one byte in ";
    final String unencodable = "fsa.dict.separator cannot be encoded in ";
    final String oneCharacter = "fsa.dict.separator must be a single character: ";
    return Stream.of(
        Arguments.of("UTF-8", "\\u00e9", oneByte + "UTF-8"),
        Arguments.of("UTF-8", "\\u20ac", oneByte + "UTF-8"),
        Arguments.of("UTF-16", "+", oneByte + "UTF-16"),
        Arguments.of("UTF-16LE", "+", oneByte + "UTF-16LE"),
        Arguments.of("US-ASCII", "\\u20ac", unencodable + "US-ASCII"),
        Arguments.of("ISO-8859-1", "\\u20ac", unencodable + "ISO-8859-1"),
        Arguments.of("UTF-8", "\\uD800", unencodable + "UTF-8"),
        Arguments.of("UTF-8", "\\uDC00", unencodable + "UTF-8"),
        Arguments.of("UTF-8", "\\uD83D\\uDE00", oneCharacter + "'\uD83D\uDE00'"),
        Arguments.of("UTF-8", "++", oneCharacter + "'++'"),
        Arguments.of("UTF-8", "", oneCharacter + "''"));
  }

  /**
   * Invalid metadata is rejected before the dictionary stream is read.
   *
   * @param charset The dictionary charset.
   * @param separator The separator property.
   * @param message The expected message.
   */
  @ParameterizedTest
  @MethodSource("invalidSeparators")
  void testInvalidSeparators(String charset, String separator, String message) {
    Assertions.assertEquals(message, Assertions.assertThrows(InvalidFormatException.class,
        () -> MorfologikDictionaryReader.read(unread(), info(charset, separator))).getMessage());
  }

  /** A charset name the JVM does not support is rejected with the name. */
  @Test
  void testUnsupportedCharset() {
    Assertions.assertEquals("fsa.dict.encoding names an unsupported charset: 'no-such-charset'",
        Assertions.assertThrows(InvalidFormatException.class,
            () -> MorfologikDictionary.read(unread(), info("no-such-charset", "+")))
            .getMessage());
  }

  /**
   * Field bytes must be valid in the dictionary charset.
   *
   * @param field The field to corrupt.
   * @param cfsa Whether to use CFSA2 instead of FSA5.
   */
  @ParameterizedTest
  @CsvSource({"0,false", "1,false", "2,false", "0,true", "1,true", "2,true"})
  void testInvalidBinaryText(int field, boolean cfsa) {
    final byte[] sequence = {'x', '+', 'y', '+', 'z'};
    sequence[field * 2] = (byte) 0xff;
    Assertions.assertThrows(IOException.class,
        () -> MorfologikDictionaryReader.read(automaton(sequence, cfsa), (byte) '+',
            BaseFormEncoding.NONE, StandardCharsets.UTF_8));
  }

  /** A valid surface form can still decode to an incomplete UTF-8 lemma. */
  @Test
  void testInvalidDecodedLemma() {
    final byte[] sequence = {(byte) 0xc3, (byte) 0xa9, '+', 'B', '+', 'N'};
    Assertions.assertThrows(IOException.class,
        () -> MorfologikDictionaryReader.read(automaton(sequence, false), (byte) '+',
            BaseFormEncoding.SUFFIX, StandardCharsets.UTF_8));
  }

  /**
   * Invalid UTF-8 must not become a replacement character in a text dictionary.
   *
   * @param field The field to corrupt.
   */
  @ParameterizedTest
  @CsvSource({"0", "1", "2"})
  void testInvalidTextTable(int field) {
    final byte[] row = {'x', '\t', 'y', '\t', 'z', '\n', 'x', '\t', 'y', '\t', 'z'};
    row[6 + field * 2] = (byte) 0xff;
    Assertions.assertEquals("PoliMorf table is not valid UTF-8 at or after line 1",
        Assertions.assertThrows(InvalidFormatException.class,
            () -> PoliMorfDictionaryReader.read(new ByteArrayInputStream(row))).getMessage());
  }

  /**
   * A byte order mark at the start of the metadata is not part of the first key.
   *
   * @throws IOException If loading fails.
   */
  @Test
  void testMetadataWithByteOrderMark() throws IOException {
    final MorfologikDictionary dictionary = MorfologikDictionary.read(
        FsaTestData.stream(FsaTestData.UTF8_DICTIONARY_BASE64),
        FsaTestData.info("\ufeff" + FsaTestData.UTF8_INFO));
    Assertions.assertEquals(List.of(new MorfologikWordData("mouse", "NN")),
        dictionary.lookup("mice"));
  }

  /** Invalid metadata bytes are reported even when they occur in a comment. */
  @Test
  void testInvalidMetadataUtf8() {
    final byte[] metadata = ("fsa.dict.separator=+\nfsa.dict.encoding=UTF-8\n"
        + "fsa.dict.encoder=NONE\n#x").getBytes(StandardCharsets.UTF_8);
    metadata[metadata.length - 1] = (byte) 0xff;
    Assertions.assertEquals(".info metadata is not valid UTF-8", Assertions.assertThrows(
        InvalidFormatException.class, () -> MorfologikDictionaryReader.read(
            automaton("word+lemma+NN".getBytes(StandardCharsets.UTF_8), false),
            new ByteArrayInputStream(metadata))).getMessage());
  }

  /**
   * Encoder names allow surrounding ASCII whitespace in properties files.
   *
   * @param encoder The encoder property value.
   * @throws IOException If loading fails.
   */
  @ParameterizedTest
  @ValueSource(strings = {"NONE ", " NONE ", "\\tNoNe\\t", "\\fnone\\f",
      "\\nnone\\r", "\\u0000NONE\\u0000"})
  void testEncoderWhitespace(String encoder) throws IOException {
    final String metadata = "fsa.dict.separator=+\nfsa.dict.encoding=UTF-8\n"
        + "fsa.dict.encoder=" + encoder + "\n";
    final DictionaryLemmatizer dictionary = MorfologikDictionaryReader.read(
        automaton("word+lemma+NN".getBytes(StandardCharsets.UTF_8), false),
        new ByteArrayInputStream(metadata.getBytes(StandardCharsets.UTF_8)));
    Assertions.assertEquals(List.of(List.of("lemma")),
        dictionary.lemmatize(List.of("word"), List.of("NN")));
  }

  /** {@return encoder values that are not an encoder name, with the name the message shows} */
  private static Stream<Arguments> invalidEncoders() {
    return Stream.of(
        Arguments.of("NO NE", "NO NE"),
        Arguments.of("none\\u00a0", "none\u00a0"),
        Arguments.of("\\u2003NONE", "\u2003NONE"),
        Arguments.of(" NONE extra ", "NONE extra"),
        Arguments.of(" ", ""),
        Arguments.of("\\t\\n", ""),
        Arguments.of("circumfix", "circumfix"));
  }

  /**
   * Whitespace handling does not allow unknown or internally separated encoder names.
   *
   * @param encoder The invalid encoder property.
   * @param name The trimmed name the message shows.
   */
  @ParameterizedTest
  @MethodSource("invalidEncoders")
  void testInvalidEncoderWhitespace(String encoder, String name) {
    final String metadata = "fsa.dict.separator=+\nfsa.dict.encoding=UTF-8\n"
        + "fsa.dict.encoder=" + encoder + "\n";
    Assertions.assertEquals(
        "fsa.dict.encoder must be one of [NONE, SUFFIX, PREFIX, INFIX]: '" + name + "'",
        Assertions.assertThrows(InvalidFormatException.class, () -> MorfologikDictionaryReader.read(
            InputStream.nullInputStream(),
            new ByteArrayInputStream(metadata.getBytes(StandardCharsets.UTF_8)))).getMessage());
  }

  /**
   * Unmappable bytes are rejected by both dictionary readers.
   *
   * @param field The field to corrupt.
   */
  @ParameterizedTest
  @CsvSource({"0", "1", "2"})
  void testUnmappableText(int field) {
    final Charset charset = Charset.forName("windows-1252");
    final byte[] row = {'x', '\t', 'y', '\t', 'z'};
    row[field * 2] = (byte) 0x81;
    Assertions.assertEquals("PoliMorf table is not valid windows-1252 at or after line 1",
        Assertions.assertThrows(InvalidFormatException.class,
            () -> PoliMorfDictionaryReader.read(new ByteArrayInputStream(row), charset))
            .getMessage());
    row[1] = '+';
    row[3] = '+';
    Assertions.assertThrows(IOException.class,
        () -> MorfologikDictionaryReader.read(automaton(row, true),
            (byte) '+', BaseFormEncoding.NONE, charset));
  }

  /**
   * Returns metadata encoded as UTF-8, independently of the dictionary encoding.
   *
   * @param charset The dictionary charset.
   * @param separator The separator property.
   * @return The metadata stream.
   */
  private InputStream info(String charset, String separator) {
    return new ByteArrayInputStream(("fsa.dict.separator=" + separator
        + "\nfsa.dict.encoding=" + charset + "\nfsa.dict.encoder=NONE\n")
        .getBytes(StandardCharsets.UTF_8));
  }

  /**
   * Returns a dictionary stream that must not be read.
   *
   * @return A stream that fails the test when read.
   */
  private InputStream unread() {
    return new InputStream() {
      /** {@inheritDoc} */
      @Override
      public int read() {
        throw new AssertionError("invalid metadata must not read the dictionary");
      }
    };
  }

  /**
   * Builds one accepted sequence in either supported automaton format.
   *
   * @param sequence The accepted bytes.
   * @param cfsa Whether to use CFSA2 instead of FSA5.
   * @return The dictionary stream.
   */
  private InputStream automaton(byte[] sequence, boolean cfsa) {
    return new ByteArrayInputStream(cfsa ? FsaTestData.singleCfsaSequence(sequence)
        : FsaTestData.singleSequence(sequence));
  }
}
