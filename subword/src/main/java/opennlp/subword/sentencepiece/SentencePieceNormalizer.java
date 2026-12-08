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

import java.io.Serializable;

import opennlp.tools.util.InvalidFormatException;

/**
 * The model-embedded text normalizer of a SentencePiece model, operating in UTF-8 byte space.
 *
 * <p>Normalization applies the model's precompiled character map (leftmost-longest replacement
 * rules over UTF-8 prefixes), collapses and trims whitespace, optionally prepends the
 * word-boundary marker, and escapes spaces to U+2581. Alongside the normalized bytes it produces
 * {@code normToOrig}, mapping every normalized byte to the offset of the original byte chunk it
 * was derived from, with one trailing entry for the end position; that map is what lets every
 * downstream piece report an exact span of the caller's text.</p>
 */
final class SentencePieceNormalizer implements Serializable {

  private static final long serialVersionUID = -3059745470932191300L;

  // U+2581 LOWER ONE EIGHTH BLOCK in UTF-8, the escaped form of a space.
  static final byte[] SPACE_SYMBOL = {(byte) 0xE2, (byte) 0x96, (byte) 0x81};

  // U+FFFD REPLACEMENT CHARACTER in UTF-8, emitted for a malformed byte.
  private static final byte[] REPLACEMENT_CHAR = {(byte) 0xEF, (byte) 0xBF, (byte) 0xBD};

  private final DoubleArrayTrie trie;
  private final byte[] blob;
  private final int replacementsFrom;
  private final boolean addDummyPrefix;
  private final boolean removeExtraWhitespaces;
  private final boolean escapeWhitespaces;
  private final boolean treatWhitespaceAsSuffix;
  private final PieceTrie userDefinedMatcher;
  // For each possible first byte, whether any character-map rule or user-defined symbol starts
  // with it; a clear bit means normalizePrefix passes the byte through raw.
  private final boolean[] ruleLead = new boolean[256];

  /**
   * Instantiates the normalizer.
   *
   * @param precompiledCharsMap     The serialized character map; empty when the model has none.
   * @param addDummyPrefix          Whether a word-boundary marker is prepended.
   * @param removeExtraWhitespaces  Whether leading, trailing, and repeated whitespace collapses.
   * @param escapeWhitespaces       Whether spaces become U+2581.
   * @param treatWhitespaceAsSuffix Whether the dummy marker is appended instead of prepended.
   * @param userDefinedMatcher      Longest-match trie over user-defined symbols that must pass
   *                                through without normalization, or {@code null} when the model
   *                                defines none.
   * @throws InvalidFormatException Thrown if the character map has an invalid structure.
   */
  SentencePieceNormalizer(byte[] precompiledCharsMap, boolean addDummyPrefix,
                          boolean removeExtraWhitespaces, boolean escapeWhitespaces,
                          boolean treatWhitespaceAsSuffix, PieceTrie userDefinedMatcher)
      throws InvalidFormatException {
    if (precompiledCharsMap.length == 0) {
      trie = null;
      blob = null;
      replacementsFrom = 0;
    } else {
      // Layout: <trie size, 4-byte little-endian><double-array trie><replacement blob>.
      if (precompiledCharsMap.length <= 4) {
        throw new InvalidFormatException("The precompiled character map is truncated.");
      }
      final long trieSize = (precompiledCharsMap[0] & 0xFFL)
          | (precompiledCharsMap[1] & 0xFFL) << 8
          | (precompiledCharsMap[2] & 0xFFL) << 16
          | (precompiledCharsMap[3] & 0xFFL) << 24;
      if (trieSize >= precompiledCharsMap.length - 4) {
        throw new InvalidFormatException(
            "The precompiled character map declares a trie of " + trieSize
                + " bytes but only " + (precompiledCharsMap.length - 4) + " bytes follow.");
      }
      if (trieSize < 1024 || (trieSize & 0x3FF) != 0) {
        throw new InvalidFormatException(
            "The precompiled character map trie size " + trieSize
                + " is not a positive multiple of 1024.");
      }
      if (precompiledCharsMap[precompiledCharsMap.length - 1] != 0) {
        throw new InvalidFormatException(
            "The precompiled character map replacement block is not null-terminated.");
      }
      replacementsFrom = 4 + (int) trieSize;
      trie = new DoubleArrayTrie(precompiledCharsMap, 4, (int) trieSize,
          precompiledCharsMap.length - replacementsFrom);
      blob = precompiledCharsMap;
    }
    this.addDummyPrefix = addDummyPrefix;
    this.removeExtraWhitespaces = removeExtraWhitespaces;
    this.escapeWhitespaces = escapeWhitespaces;
    this.treatWhitespaceAsSuffix = treatWhitespaceAsSuffix;
    this.userDefinedMatcher = userDefinedMatcher;
    for (int b = 0; b < 256; b++) {
      final boolean charsMapLead = trie != null && trie.hasTransitionFromRoot(b);
      final boolean userDefinedLead = userDefinedMatcher != null
          && userDefinedMatcher.step(userDefinedMatcher.root(), (byte) b) != PieceTrie.DEAD;
      ruleLead[b] = charsMapLead || userDefinedLead;
    }
  }

  /**
   * The normalized bytes plus the normalized-byte to original-byte offset map. The arrays are
   * builder-backed and may be oversized; {@code length} bytes are valid, and the offset map
   * contains {@code length + 1} entries.
   */
  record Normalized(byte[] bytes, int length, int[] normToOrig) {
  }

  /**
   * One normalization step: {@code consumed} input bytes produced {@code data[from, to)}. The data
   * array is the input itself (pass-through), the replacement blob, or the replacement character.
   */
  private static final class Chunk {

    private byte[] data;
    private int from;
    private int to;
    private int consumed;

    /** {@return whether this chunk is exactly one ASCII space byte} */
    boolean isSingleSpace() {
      return to - from == 1 && data[from] == ' ';
    }
  }

  /**
   * Normalizes UTF-8 input.
   *
   * @param input       The buffer holding well-formed UTF-8 bytes; must not be {@code null}.
   * @param inputLength The number of valid bytes in {@code input}.
   * @return The normalized bytes with the offset map; the arrays are builder-backed, valid for
   *     {@code length} bytes and {@code length + 1} map entries.
   */
  Normalized normalize(byte[] input, int inputLength) {
    final ByteBuilder normalized = new ByteBuilder(inputLength + (inputLength >> 1) + 4);
    final IntBuilder normToOrig = new IntBuilder(inputLength + (inputLength >> 1) + 5);
    final Chunk chunk = new Chunk();

    int from = 0;
    int consumed = 0;

    // Ignores leading whitespace.
    if (removeExtraWhitespaces) {
      while (from < inputLength) {
        normalizePrefix(input, inputLength, from, chunk);
        if (!chunk.isSingleSpace()) {
          break;
        }
        from += chunk.consumed;
        consumed += chunk.consumed;
      }
    }

    // All input was whitespace.
    if (from >= inputLength) {
      normToOrig.append(consumed);
      return new Normalized(normalized.array(), 0, normToOrig.array());
    }

    final byte[] spaceSymbol = escapeWhitespaces ? SPACE_SYMBOL : SINGLE_SPACE;

    if (!treatWhitespaceAsSuffix && addDummyPrefix) {
      appendSpace(normalized, normToOrig, spaceSymbol, consumed);
    }

    boolean isPrevSpace = removeExtraWhitespaces;
    while (from < inputLength) {
      final int lead = input[from] & 0xFF;
      // An ASCII byte no rule starts with passes through raw: the chunk is the byte itself, no
      // leading-space stripping applies, and it does not end in a space.
      if (lead < 0x80 && lead != ' ' && !ruleLead[lead]) {
        normalized.append(input[from]);
        normToOrig.append(consumed);
        consumed++;
        from++;
        isPrevSpace = false;
        continue;
      }

      normalizePrefix(input, inputLength, from, chunk);
      int spFrom = chunk.from;
      final int spTo = chunk.to;
      final byte[] spData = chunk.data;

      // Only U+0020 counts as whitespace here, as in the reference SentencePiece normalizer. The
      // model's rules (nmt_nfkc and its variants) already map other whitespace to U+0020; an
      // identity model keeps it as ordinary text, and so does SentencePiece.
      // Removes leading spaces in the chunk if the preceding chunk ended with whitespace.
      while (isPrevSpace && spFrom < spTo && spData[spFrom] == ' ') {
        spFrom++;
      }

      if (spFrom < spTo) {
        for (int n = spFrom; n < spTo; n++) {
          if (spData[n] == ' ') {
            appendSpace(normalized, normToOrig, spaceSymbol, consumed);
          } else {
            normalized.append(spData[n]);
            normToOrig.append(consumed);
          }
        }
        isPrevSpace = spData[spTo - 1] == ' ';
      }

      consumed += chunk.consumed;
      from += chunk.consumed;
      if (!removeExtraWhitespaces) {
        isPrevSpace = false;
      }
    }

    // Ignores trailing whitespace.
    if (removeExtraWhitespaces) {
      while (normalized.endsWith(spaceSymbol)) {
        final int length = normalized.length() - spaceSymbol.length;
        consumed = normToOrig.get(length);
        normalized.truncate(length);
        normToOrig.truncate(length);
      }
    }

    if (treatWhitespaceAsSuffix && addDummyPrefix) {
      appendSpace(normalized, normToOrig, spaceSymbol, consumed);
    }

    normToOrig.append(consumed);
    if (normToOrig.length() != normalized.length() + 1) {
      throw new IllegalStateException("The offset map has " + normToOrig.length()
          + " entries for " + normalized.length() + " normalized bytes.");
    }
    return new Normalized(normalized.array(), normalized.length(), normToOrig.array());
  }

  private static final byte[] SINGLE_SPACE = {' '};

  /**
   * Appends the space symbol to the normalized output, mapping each of its bytes to the same
   * original-byte offset.
   *
   * @param normalized  The normalized-byte builder to append to.
   * @param normToOrig  The offset-map builder to append to.
   * @param spaceSymbol The bytes of the (possibly escaped) space symbol.
   * @param consumed    The original-byte offset the symbol maps back to.
   */
  private void appendSpace(ByteBuilder normalized, IntBuilder normToOrig,
                                  byte[] spaceSymbol, int consumed) {
    normalized.append(spaceSymbol, 0, spaceSymbol.length);
    for (int i = 0; i < spaceSymbol.length; i++) {
      normToOrig.append(consumed);
    }
  }

  /**
   * Fills the scratch with the normalized form of the longest applicable prefix of
   * {@code input[from, inputLength)}: a user-defined symbol passes through raw, otherwise the
   * longest character-map rule applies, otherwise one code point passes through raw (or becomes
   * U+FFFD when the lead byte is malformed).
   *
   * @param input       The UTF-8 input buffer.
   * @param inputLength The number of valid bytes in {@code input}.
   * @param from        The offset to normalize from.
   * @param chunk       The scratch to fill.
   */
  private void normalizePrefix(byte[] input, int inputLength, int from, Chunk chunk) {
    if (userDefinedMatcher != null) {
      final int matched = userDefinedMatcher.longestMatch(input, inputLength, from);
      if (matched > 0) {
        chunk.data = input;
        chunk.from = from;
        chunk.to = from + matched;
        chunk.consumed = matched;
        return;
      }
    }

    if (trie != null) {
      final long match = trie.longestPrefixMatch(input, from, inputLength);
      if (match >= 0) {
        final int value = (int) (match >>> 32);
        final int length = (int) (match & 0xFFFFFFFFL);
        // A value past the replacement strings names no rule, as in the reference. Comparing it
        // with the replacement length rather than adding it to their start cannot overflow.
        if (value < blob.length - replacementsFrom) {
          final int replacementFrom = replacementsFrom + value;
          int replacementTo = replacementFrom;
          while (blob[replacementTo] != 0) {
            replacementTo++;
          }
          chunk.data = blob;
          chunk.from = replacementFrom;
          chunk.to = replacementTo;
          chunk.consumed = length;
          return;
        }
      }
    }

    final int charLength = sequenceLength(input, from, inputLength);
    if (charLength < 0) {
      // As in the reference, a malformed sequence becomes U+FFFD for one byte at a time.
      chunk.data = REPLACEMENT_CHAR;
      chunk.from = 0;
      chunk.to = REPLACEMENT_CHAR.length;
      chunk.consumed = 1;
      return;
    }
    chunk.data = input;
    chunk.from = from;
    chunk.to = from + charLength;
    chunk.consumed = charLength;
  }

  /**
   * Returns the byte length of a UTF-8 sequence from its lead byte; trail and malformed lead bytes
   * report one byte.
   *
   * @param lead The lead byte.
   * @return The sequence length in bytes, from one to four.
   */
  static int utf8Length(byte lead) {
    final int high = (lead & 0xFF) >>> 4;
    if (high < 0xC) {
      return 1;
    }
    return switch (high) {
      case 0xC, 0xD -> 2;
      case 0xE -> 3;
      default -> 4;
    };
  }

  /**
   * Returns the length of the UTF-8 sequence at {@code from}. For a well-formed sequence, that is
   * its length. For malformed bytes, it is the negated length of their maximal subpart: the
   * longest start of a well-formed sequence, or the first byte alone, which a decoder replaces
   * with one U+FFFD. The well-formed sequences are those of the Unicode Standard, table 3-7: no
   * overlong form, no surrogate, nothing past U+10FFFF.
   *
   * @param bytes The UTF-8 buffer.
   * @param from  The offset of the first byte; below {@code to}.
   * @param to    The exclusive end of the valid bytes.
   * @return The length of a well-formed sequence, from one to four, or the negated length of a
   *     maximal subpart, from minus one to minus three.
   */
  static int sequenceLength(byte[] bytes, int from, int to) {
    final int lead = bytes[from] & 0xFF;
    if (lead < 0x80) {
      return 1;
    }
    final int length;
    // The range of the second byte; the later ones are always 0x80 to 0xBF.
    int low = 0x80;
    int high = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
      length = 2;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      length = 3;
      if (lead == 0xE0) {
        low = 0xA0;
      } else if (lead == 0xED) {
        high = 0x9F;
      }
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      length = 4;
      if (lead == 0xF0) {
        low = 0x90;
      } else if (lead == 0xF4) {
        high = 0x8F;
      }
    } else {
      return -1;
    }
    for (int i = 1; i < length; i++) {
      if (from + i >= to) {
        return -i;
      }
      final int b = bytes[from + i] & 0xFF;
      if (b < low || b > high) {
        return -i;
      }
      low = 0x80;
      high = 0xBF;
    }
    return length;
  }

  /**
   * Decodes the code point of a well-formed UTF-8 sequence.
   *
   * @param bytes  The UTF-8 buffer.
   * @param from   The offset of the lead byte.
   * @param length The sequence length in bytes, from one to four, as
   *               {@link #sequenceLength(byte[], int, int)} returns it.
   * @return The decoded code point.
   */
  static int codePointAt(byte[] bytes, int from, int length) {
    return switch (length) {
      case 1 -> bytes[from] & 0x7F;
      case 2 -> (bytes[from] & 0x1F) << 6 | (bytes[from + 1] & 0x3F);
      case 3 -> (bytes[from] & 0x0F) << 12 | (bytes[from + 1] & 0x3F) << 6
          | (bytes[from + 2] & 0x3F);
      default -> (bytes[from] & 0x07) << 18 | (bytes[from + 1] & 0x3F) << 12
          | (bytes[from + 2] & 0x3F) << 6 | (bytes[from + 3] & 0x3F);
    };
  }
}
