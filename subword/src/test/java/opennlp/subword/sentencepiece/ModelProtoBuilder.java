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
package opennlp.subword.sentencepiece;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

/**
 * Hand-encodes small SentencePiece {@code ModelProto} messages for tests that need a model
 * feature the trained fixture models do not have, or a malformed model.
 *
 * <p>The builder writes the protocol-buffer wire format directly: the pieces in the order they
 * are added, then the trainer spec, then the normalizer spec, each sub-message only when a field
 * of it was set. A score of zero is not written, as in a model that leaves it at its default.</p>
 */
final class ModelProtoBuilder {

  /** The piece type of an ordinary vocabulary piece. */
  static final int NORMAL = ModelProtoReader.RawModel.TYPE_NORMAL;

  /** The piece type of the unknown piece. */
  static final int UNKNOWN = ModelProtoReader.RawModel.TYPE_UNKNOWN;

  /** The piece type of a control piece such as {@code <s>}. */
  static final int CONTROL = ModelProtoReader.RawModel.TYPE_CONTROL;

  /** The piece type of a user-defined symbol. */
  static final int USER_DEFINED = ModelProtoReader.RawModel.TYPE_USER_DEFINED;

  /** The piece type of a byte-fallback piece. */
  static final int BYTE = ModelProtoReader.RawModel.TYPE_BYTE;

  private static final String HEX_DIGITS = "0123456789ABCDEF";

  private final ByteArrayOutputStream pieces = new ByteArrayOutputStream();
  private final ByteArrayOutputStream trainer = new ByteArrayOutputStream();
  private final ByteArrayOutputStream normalizer = new ByteArrayOutputStream();

  /**
   * Adds a piece.
   *
   * @param piece The piece text.
   * @param score The score; zero is left out of the encoding.
   * @param type  The piece type.
   * @return This builder.
   */
  ModelProtoBuilder piece(String piece, float score, int type) {
    final ByteArrayOutputStream inner = new ByteArrayOutputStream();
    lengthDelimited(inner, 1, piece.getBytes(StandardCharsets.UTF_8));
    if (score != 0) {
      tag(inner, 2, 5);
      final int bits = Float.floatToRawIntBits(score);
      for (int shift = 0; shift < Integer.SIZE; shift += Byte.SIZE) {
        inner.write(bits >>> shift);
      }
    }
    varintField(inner, 3, type);
    lengthDelimited(pieces, 1, inner.toByteArray());
    return this;
  }

  /**
   * Adds a piece of the {@link #NORMAL} type.
   *
   * @param piece The piece text.
   * @param score The score.
   * @return This builder.
   */
  ModelProtoBuilder normal(String piece, float score) {
    return piece(piece, score, NORMAL);
  }

  /**
   * Adds the 256 byte pieces {@code <0x00>} to {@code <0xFF>}.
   *
   * @return This builder.
   */
  ModelProtoBuilder bytePieces() {
    return bytePieces(-1, null);
  }

  /**
   * Adds the 256 byte pieces {@code <0x00>} to {@code <0xFF>}, replacing the piece of one byte
   * value with other text.
   *
   * @param replacedByte The byte value whose piece is replaced, or {@code -1} for none.
   * @param replacement  The text of the replaced piece.
   * @return This builder.
   */
  ModelProtoBuilder bytePieces(int replacedByte, String replacement) {
    for (int b = 0; b < 256; b++) {
      final String piece = "<0x" + HEX_DIGITS.charAt(b >>> 4) + HEX_DIGITS.charAt(b & 0xF) + ">";
      piece(b == replacedByte ? replacement : piece, 0, BYTE);
    }
    return this;
  }

  /**
   * Sets the segmentation algorithm.
   *
   * @param modelType The {@code TrainerSpec.model_type} value.
   * @return This builder.
   */
  ModelProtoBuilder modelType(int modelType) {
    varintField(trainer, 3, modelType);
    return this;
  }

  /**
   * Enables byte fallback.
   *
   * @return This builder.
   */
  ModelProtoBuilder byteFallback() {
    varintField(trainer, 35, 1);
    return this;
  }

  /**
   * Sets whether the dummy whitespace goes after the text rather than before it.
   *
   * @param suffix The {@code TrainerSpec.treat_whitespace_as_suffix} value.
   * @return This builder.
   */
  ModelProtoBuilder treatWhitespaceAsSuffix(boolean suffix) {
    varintField(trainer, 24, suffix ? 1 : 0);
    return this;
  }

  /**
   * Sets the precompiled character map.
   *
   * @param charsMap The serialized map, as {@link #charsMap(int[], byte[])} builds it.
   * @return This builder.
   */
  ModelProtoBuilder charsMap(byte[] charsMap) {
    lengthDelimited(normalizer, 2, charsMap);
    return this;
  }

  /**
   * Sets whether a whitespace is put in front of the text.
   *
   * @param add The {@code NormalizerSpec.add_dummy_prefix} value.
   * @return This builder.
   */
  ModelProtoBuilder addDummyPrefix(boolean add) {
    varintField(normalizer, 3, add ? 1 : 0);
    return this;
  }

  /**
   * Sets whether leading, trailing and repeated spaces are removed.
   *
   * @param remove The {@code NormalizerSpec.remove_extra_whitespaces} value.
   * @return This builder.
   */
  ModelProtoBuilder removeExtraWhitespaces(boolean remove) {
    varintField(normalizer, 4, remove ? 1 : 0);
    return this;
  }

  /**
   * Sets whether a space is written as U+2581.
   *
   * @param escape The {@code NormalizerSpec.escape_whitespaces} value.
   * @return This builder.
   */
  ModelProtoBuilder escapeWhitespaces(boolean escape) {
    varintField(normalizer, 5, escape ? 1 : 0);
    return this;
  }

  /** {@return the encoded model} */
  byte[] build() {
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    out.writeBytes(pieces.toByteArray());
    if (trainer.size() > 0) {
      lengthDelimited(out, 2, trainer.toByteArray());
    }
    if (normalizer.size() > 0) {
      lengthDelimited(out, 3, normalizer.toByteArray());
    }
    return out.toByteArray();
  }

  /**
   * Loads the encoded model.
   *
   * @return The tokenizer.
   * @throws IOException Thrown if the model is rejected.
   */
  SentencePieceTokenizer load() throws IOException {
    return SentencePieceTokenizer.load(new ByteArrayInputStream(build()));
  }

  /**
   * Serializes a precompiled character map: the trie size, the trie units in little-endian
   * order, then the replacement strings.
   *
   * @param units        The double-array units.
   * @param replacements The replacement strings, each ended by a zero byte.
   * @return The serialized map.
   */
  static byte[] charsMap(int[] units, byte[] replacements) {
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    writeInt(out, units.length * Integer.BYTES);
    for (final int unit : units) {
      writeInt(out, unit);
    }
    out.writeBytes(replacements);
    return out.toByteArray();
  }

  /**
   * Builds the 256 units of a character map with one rule, from {@code "a"} to the replacement
   * that the unit at the leaf position names. The root's children start at unit 1, so the unit of
   * {@code "a"} is {@code 1 ^ 0x61 = 0x60}; its children start at {@code 0x60 ^ 0x70 = 0x10},
   * which is the leaf position.
   *
   * @param leaf The unit at the leaf position: a leaf flag and a replacement offset.
   * @return The units.
   */
  static int[] ruleForA(int leaf) {
    final int[] units = new int[256];
    units[0] = 1 << 10;
    units[0x60] = 'a' | 1 << 8 | 0x70 << 10;
    units[0x10] = leaf;
    return units;
  }

  /**
   * Writes a little-endian 32-bit value.
   *
   * @param out   The stream to write to.
   * @param value The value.
   */
  private static void writeInt(ByteArrayOutputStream out, int value) {
    for (int shift = 0; shift < Integer.SIZE; shift += Byte.SIZE) {
      out.write(value >>> shift);
    }
  }

  /**
   * Writes a varint field.
   *
   * @param out   The stream to write to.
   * @param field The field number.
   * @param value The value.
   */
  private void varintField(ByteArrayOutputStream out, int field, long value) {
    tag(out, field, 0);
    varint(out, value);
  }

  /**
   * Writes a length-delimited field.
   *
   * @param out     The stream to write to.
   * @param field   The field number.
   * @param payload The payload.
   */
  private void lengthDelimited(ByteArrayOutputStream out, int field, byte[] payload) {
    tag(out, field, 2);
    varint(out, payload.length);
    out.writeBytes(payload);
  }

  /**
   * Writes a field tag.
   *
   * @param out      The stream to write to.
   * @param field    The field number.
   * @param wireType The wire type.
   */
  private void tag(ByteArrayOutputStream out, int field, int wireType) {
    varint(out, (long) field << 3 | wireType);
  }

  /**
   * Writes a base-128 varint.
   *
   * @param out   The stream to write to.
   * @param value The value, read as unsigned.
   */
  private void varint(ByteArrayOutputStream out, long value) {
    long rest = value;
    while ((rest & ~0x7FL) != 0) {
      out.write((int) (rest & 0x7F | 0x80));
      rest >>>= 7;
    }
    out.write((int) rest);
  }
}
