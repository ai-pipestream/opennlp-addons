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

import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.util.Arrays;

import opennlp.morfologik.fsa.MorfologikDictionaryReader.BaseFormEncoding;
import opennlp.tools.util.InvalidFormatException;

/**
 * Decodes the entries of one Morfologik dictionary under its separator, base-form encoder and
 * charset. An entry is an accepted automaton sequence {@code form SEP encodedBase SEP tag};
 * an entry stored without a tag ends after the encoded base.
 *
 * <p>The encoded base starts with the encoder's control bytes, each a count or position plus
 * {@code 'A'} modulo 256, followed by bytes to append. The tag separator is searched after the
 * control bytes, as Morfologik's {@code DictionaryLookup} searches it, so a control byte equal to
 * the separator belongs to the encoded base. The first separator after the control bytes ends
 * the encoded base, so the appended bytes cannot hold the separator, and neither can the form.
 * In a multi-byte charset whose characters may contain the separator byte, such as Shift_JIS
 * or GBK with an ASCII separator, entries with such characters cannot be decoded.</p>
 */
final class MorfologikEntryDecoder {

  /** Offset added to a control value before conversion to a byte. */
  private static final int CONTROL_OFFSET = 'A';

  /** Removal count for replacement of the complete surface form. */
  private static final int REPLACE_FORM = 255;

  private final byte separator;
  private final BaseFormEncoding encoding;
  private final Charset charset;

  /**
   * Initializes a decoder.
   *
   * @param separator The byte separating the form, encoded base and tag fields.
   * @param encoding The base-form encoder.
   * @param charset The character encoding of the dictionary bytes.
   */
  MorfologikEntryDecoder(byte separator, BaseFormEncoding encoding, Charset charset) {
    this.separator = separator;
    this.encoding = encoding;
    this.charset = charset;
  }

  /**
   * Decodes every entry of an automaton.
   *
   * @param automaton The dictionary automaton.
   * @return The entries, with surface forms folded for lookup.
   * @throws InvalidFormatException Thrown if an entry has no separator or does not decode; the
   *         message names the entry by its position in stored order, counted from 1.
   */
  LemmatizerEntries expand(FsaSequenceReader automaton) throws InvalidFormatException {
    final LemmatizerEntries entries = new LemmatizerEntries();
    final CharsetDecoder decoder = charset.newDecoder();
    final int[] position = {0};
    try {
      automaton.forEachSequence(sequence -> {
        position[0]++;
        try {
          final int formEnd = indexOfSeparator(sequence, 0);
          if (formEnd < 0) {
            throw new InvalidFormatException("has no separator");
          }
          final byte[] form = Arrays.copyOf(sequence, formEnd);
          final MorfologikWordData data = decode(decoder, form, sequence, formEnd + 1);
          entries.add(text(decoder, form, 0, form.length), data.tag(), data.lemma());
        } catch (InvalidFormatException e) {
          throw new UncheckedIOException(new InvalidFormatException(
              "malformed morfologik entry " + position[0] + ": " + e.getMessage(), e));
        }
      });
    } catch (UncheckedIOException e) {
      if (e.getCause() instanceof InvalidFormatException invalid) {
        throw invalid;
      }
      throw e;
    }
    return entries;
  }

  /**
   * Decodes the encoded base and the tag stored after a form and its separator.
   *
   * @param form The encoded form.
   * @param entry The bytes holding the encoded base from {@code from} on, then optionally the
   *              separator and the tag.
   * @param from The first byte of the encoded base.
   * @return The analysis.
   * @throws InvalidFormatException Thrown if the encoded base is too short or addresses bytes
   *         the form does not have, or the lemma or tag is not valid in the charset.
   */
  MorfologikWordData decode(byte[] form, byte[] entry, int from) throws InvalidFormatException {
    return decode(charset.newDecoder(), form, entry, from);
  }

  /**
   * Finds the separator.
   *
   * @param bytes The bytes to scan.
   * @param from The position to start scanning at.
   * @return The position of the first separator at or after {@code from}, or {@code -1} if
   *         there is none.
   */
  int indexOfSeparator(byte[] bytes, int from) {
    for (int i = from; i < bytes.length; i++) {
      if (bytes[i] == separator) {
        return i;
      }
    }
    return -1;
  }

  /**
   * Recovers a base form from a surface form and its encoded representation.
   *
   * @param form The surface form bytes.
   * @param encoded The encoded base bytes: control bytes followed by literal bytes to append.
   * @return The decoded base form bytes.
   * @throws IllegalArgumentException Thrown if {@code encoded} is too short for the encoder,
   *         or removal ranges overlap or exceed {@code form}.
   */
  byte[] decodeBase(byte[] form, byte[] encoded) {
    final int prefixBytes = controlBytes();
    if (encoded.length < prefixBytes) {
      throw new IllegalArgumentException(
          encoding + " encoded base needs at least " + prefixBytes + " control byte(s)");
    }
    return switch (encoding) {
      case NONE -> encoded.clone();
      case SUFFIX -> {
        final int suffix = control(encoded[0]);
        final int keep = suffix == REPLACE_FORM ? 0 : bounded(form.length - suffix, form);
        yield join(form, keep, keep, keep, encoded);
      }
      case PREFIX -> {
        final int prefix = control(encoded[0]);
        final int suffix = control(encoded[1]);
        if (prefix == REPLACE_FORM || suffix == REPLACE_FORM) {
          yield Arrays.copyOfRange(encoded, prefixBytes, encoded.length);
        }
        final int start = bounded(prefix, form);
        final int end = requireOrdered(start, bounded(form.length - suffix, form));
        yield join(form, 0, start, end, encoded);
      }
      case INFIX -> {
        final int position = control(encoded[0]);
        final int length = control(encoded[1]);
        final int suffix = control(encoded[2]);
        if (length == REPLACE_FORM || suffix == REPLACE_FORM) {
          yield Arrays.copyOfRange(encoded, prefixBytes, encoded.length);
        }
        final int cut = bounded(position, form);
        final int resume = bounded(cut + length, form);
        final int end = requireOrdered(resume, bounded(form.length - suffix, form));
        yield join(form, cut, resume, end, encoded);
      }
    };
  }

  /**
   * Counts the control bytes preceding the appended bytes.
   *
   * @return The control byte count of the encoder.
   */
  int controlBytes() {
    return switch (encoding) {
      case NONE -> 0;
      case SUFFIX -> 1;
      case PREFIX -> 2;
      case INFIX -> 3;
    };
  }

  /**
   * Decodes an entry with a given character decoder.
   *
   * @param decoder The character decoder.
   * @param form The encoded form.
   * @param entry The bytes holding the encoded base from {@code from} on.
   * @param from The first byte of the encoded base.
   * @return The analysis.
   * @throws InvalidFormatException Thrown if the entry does not decode.
   */
  private MorfologikWordData decode(CharsetDecoder decoder, byte[] form, byte[] entry, int from)
      throws InvalidFormatException {
    final int tagSeparator = indexOfSeparator(entry, from + controlBytes());
    final int baseEnd = tagSeparator < 0 ? entry.length : tagSeparator;
    final byte[] base;
    try {
      base = decodeBase(form, Arrays.copyOfRange(entry, from, baseEnd));
    } catch (IllegalArgumentException e) {
      throw new InvalidFormatException(e.getMessage(), e);
    }
    final String lemma = text(decoder, base, 0, base.length);
    final String tag = tagSeparator < 0 ? ""
        : text(decoder, entry, tagSeparator + 1, entry.length - tagSeparator - 1);
    return new MorfologikWordData(lemma, tag);
  }

  /**
   * Decodes text in the dictionary charset, rejecting malformed and unmappable bytes.
   *
   * @param decoder The character decoder.
   * @param bytes The bytes.
   * @param offset The first byte.
   * @param length The byte count.
   * @return The text.
   * @throws InvalidFormatException Thrown if the bytes are not valid in the charset.
   */
  private String text(CharsetDecoder decoder, byte[] bytes, int offset, int length)
      throws InvalidFormatException {
    try {
      return decoder.decode(ByteBuffer.wrap(bytes, offset, length)).toString();
    } catch (CharacterCodingException e) {
      throw new InvalidFormatException("invalid " + charset + " character data", e);
    }
  }

  /**
   * Converts a control byte to an unsigned removal count or position.
   *
   * @param b A control byte of an encoded base form.
   * @return The number of bytes it stands for.
   */
  private int control(byte b) {
    return (b - CONTROL_OFFSET) & 0xff;
  }

  /**
   * Checks that a decoded control byte addresses a position inside the surface form.
   *
   * @param index The position a control byte resolved to.
   * @param form The surface form the position must fall in.
   * @return {@code index}, unchanged.
   * @throws IllegalArgumentException Thrown if {@code index} lies outside {@code form}.
   */
  private int bounded(int index, byte[] form) {
    if (index < 0 || index > form.length) {
      throw new IllegalArgumentException(
          "encoded base addresses byte " + index + " outside a form of length " + form.length);
    }
    return index;
  }

  /**
   * Checks that removed ranges do not overlap.
   *
   * @param start The start of the retained range.
   * @param end The end of the retained range.
   * @return {@code end}, unchanged.
   * @throws IllegalArgumentException Thrown if {@code start} exceeds {@code end}.
   */
  private int requireOrdered(int start, int end) {
    if (start > end) {
      throw new IllegalArgumentException("encoded base removal ranges overlap");
    }
    return end;
  }

  /**
   * Concatenates the kept bytes of the surface form, which are {@code [0, headEnd)} and
   * {@code [tailFrom, tailEnd)}, with the literal bytes of the encoded base.
   *
   * @param form The surface form bytes.
   * @param headEnd The position just past the last kept byte before the dropped run.
   * @param tailFrom The first kept byte after the dropped run.
   * @param tailEnd The position just past the last kept byte of {@code form}.
   * @param encoded The encoded base bytes.
   * @return The decoded base form bytes.
   */
  private byte[] join(byte[] form, int headEnd, int tailFrom, int tailEnd, byte[] encoded) {
    final int appendFrom = controlBytes();
    final int tail = tailEnd - tailFrom;
    final int appended = encoded.length - appendFrom;
    final byte[] out = new byte[headEnd + tail + appended];
    System.arraycopy(form, 0, out, 0, headEnd);
    System.arraycopy(form, tailFrom, out, headEnd, tail);
    System.arraycopy(encoded, appendFrom, out, headEnd + tail, appended);
    return out;
  }
}
