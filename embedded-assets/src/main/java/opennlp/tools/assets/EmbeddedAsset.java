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

package opennlp.tools.assets;

import java.util.Arrays;
import java.util.Base64;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * An encoded payload with source spans, a format, and metadata from its header.
 *
 * <p>Format names are open strings; the constants identify selected formats.
 * Both spans refer to the original text. Callers can decode the payload or replace
 * the full span while retaining its source location.</p>
 *
 * @param span The full location in the original text, including any URI prefix around
 *             the payload. Must not be {@code null}.
 * @param payload The location of the encoded payload within {@code span}, including
 *                permitted line separators. Must not be {@code null} and must lie
 *                inside {@code span}.
 * @param format The format, for example {@link #FORMAT_PNG}: sniffed from the decoded
 *               header when it carries a known magic, otherwise as the carrying URI
 *               declared it. Must not be {@code null} or blank.
 * @param mediaType The media type, either as declared by the carrying URI or derived
 *                  from the format. Must not be {@code null} or blank.
 * @param decodedLength The length of the decoded bytes.
 * @param width The positive pixel width, or -1 when unknown.
 * @param height The positive pixel height, or -1 when unknown.
 * @param encoding How the payload is written. Must not be {@code null}.
 *
 * @since 3.0.0
 */
public record EmbeddedAsset(Span span, Span payload, String format, String mediaType,
                            long decodedLength, int width, int height, Encoding encoding) {

  /** How an asset's payload is written in the text. */
  public enum Encoding {
    /**
     * Standard base64, MIME-wrapped base64, or base64url, possibly with quoted-printable
     * soft line breaks.
     */
    BASE64,
    /** Pairs of hexadecimal digits, possibly separated, prefixed with {@code 0x}, or wrapped. */
    HEX
  }

  /** A PNG image. */
  public static final String FORMAT_PNG = "png";

  /** A JPEG image. */
  public static final String FORMAT_JPEG = "jpeg";

  /** A GIF image. */
  public static final String FORMAT_GIF = "gif";

  /** A WebP image. */
  public static final String FORMAT_WEBP = "webp";

  /** A RIFF wave audio file. */
  public static final String FORMAT_WAV = "wav";

  /** A PDF document. */
  public static final String FORMAT_PDF = "pdf";

  /** A zip archive, which is also the container of the common office formats. */
  public static final String FORMAT_ZIP = "zip";

  /** A TIFF image, in either byte order. */
  public static final String FORMAT_TIFF = "tiff";

  /** A gzip-compressed stream. */
  public static final String FORMAT_GZIP = "gzip";

  /** A 7z archive. */
  public static final String FORMAT_SEVEN_ZIP = "7z";

  /** A RAR archive. */
  public static final String FORMAT_RAR = "rar";

  /** A FLAC audio stream. */
  public static final String FORMAT_FLAC = "flac";

  /** An Ogg container, the usual carrier of Vorbis and Opus audio. */
  public static final String FORMAT_OGG = "ogg";

  /** A standard MIDI file. */
  public static final String FORMAT_MIDI = "midi";

  /** A SQLite database file. */
  public static final String FORMAT_SQLITE = "sqlite";

  /** An ELF executable or shared object. */
  public static final String FORMAT_ELF = "elf";

  /** A Windows Portable Executable. */
  public static final String FORMAT_PE = "pe";

  /** A Java class file. */
  public static final String FORMAT_CLASS = "class";

  /** A WOFF font. */
  public static final String FORMAT_WOFF = "woff";

  /** A WOFF2 font. */
  public static final String FORMAT_WOFF2 = "woff2";

  /** An MP3 audio stream carrying an ID3 metadata block. */
  public static final String FORMAT_MP3 = "mp3";

  /** An OLE2 compound document, the container of the legacy Office formats. */
  public static final String FORMAT_OLE2 = "ole2";

  /** A Zstandard-compressed stream. */
  public static final String FORMAT_ZSTD = "zstd";

  /** A WebAssembly module. */
  public static final String FORMAT_WASM = "wasm";

  /** A RIFF AVI video. */
  public static final String FORMAT_AVI = "avi";

  /** A JSON Web Token in compact serialization. */
  public static final String FORMAT_JWT = "jwt";

  /**
   * Encoded data without a recognized signature, reported only by a detector configured
   * with {@link CursorAssetDetector#withUnknownBase64()}.
   */
  public static final String FORMAT_UNKNOWN = "unknown";

  /**
   * Initializes a base64 asset.
   *
   * @param span The full location in the original text. Must not be {@code null}.
   * @param payload The location of the encoded payload within {@code span}. Must not be
   *                {@code null}.
   * @param format The format. Must not be {@code null} or blank.
   * @param mediaType The media type. Must not be {@code null} or blank.
   * @param decodedLength The length of the decoded bytes.
   * @param width The positive pixel width, or -1 when unknown.
   * @param height The positive pixel height, or -1 when unknown.
   * @throws IllegalArgumentException Thrown if a value is invalid, as for the canonical
   *         constructor.
   */
  public EmbeddedAsset(Span span, Span payload, String format, String mediaType,
                       long decodedLength, int width, int height) {
    this(span, payload, format, mediaType, decodedLength, width, height, Encoding.BASE64);
  }

  /**
   * Validates the asset.
   *
   * @throws IllegalArgumentException Thrown if a span is {@code null}, {@code payload}
   *         lies outside {@code span}, {@code format} or {@code mediaType} is
   *         {@code null} or blank, {@code decodedLength} is negative, or a dimension
   *         is neither positive nor -1.
   */
  public EmbeddedAsset {
    ParamChecks.requireNonNullArg(span, "span");
    ParamChecks.requireNonNullArg(payload, "payload");
    if (payload.getStart() < span.getStart() || payload.getEnd() > span.getEnd()) {
      throw new IllegalArgumentException("payload must lie inside the span");
    }
    ParamChecks.requireNonBlank(format, "format");
    ParamChecks.requireNonBlank(mediaType, "mediaType");
    ParamChecks.requireNonNegative(decodedLength, "decodedLength");
    if (width != -1 && width <= 0) {
      throw new IllegalArgumentException("width must be positive or -1");
    }
    if (height != -1 && height <= 0) {
      throw new IllegalArgumentException("height must be positive or -1");
    }
    ParamChecks.requireNonNullArg(encoding, "encoding");
  }

  /**
   * Decodes the payload from the text the asset was detected in.
   *
   * <p>For {@link Encoding#BASE64}, standard base64, base64 wrapped with CR or LF line
   * breaks, and the base64url alphabet are accepted. Spaces and tabs before a line break
   * and a quoted-printable soft line break ({@code =} before CRLF or LF, followed by more
   * payload) are skipped. The alphabets may not be mixed, and base64url may not be
   * wrapped. For {@link Encoding#HEX}, the hexadecimal digit pairs are read and their
   * {@code 0x} prefixes, separators and line breaks skipped. The result holds the bytes
   * the payload encodes; {@link #decodedLength()} is not consulted.</p>
   *
   * @param text The original text this asset's spans refer to. Must not be
   *             {@code null}.
   * @return The decoded bytes. Never {@code null}.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}, shorter
   *         than the payload span, or the payload characters are not valid in the
   *         asset's encoding.
   */
  public byte[] decode(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    if (text.length() < payload.getEnd()) {
      throw new IllegalArgumentException("text is shorter than the payload span");
    }
    if (encoding == Encoding.HEX) {
      return decodeHex(text);
    }
    final String encoded = withoutSoftLineBreaks(
        text.subSequence(payload.getStart(), payload.getEnd()));
    boolean standardOnly = false;
    boolean urlOnly = false;
    boolean wrapped = false;
    for (int i = 0; i < encoded.length(); i++) {
      final char c = encoded.charAt(i);
      if (c == '+' || c == '/') {
        standardOnly = true;
      } else if (c == '-' || c == '_') {
        urlOnly = true;
      } else if (c == '\r' || c == '\n') {
        // Wrapped lines: MIME base64 (RFC 2045) uses CRLF, text files often LF.
        wrapped = true;
      } else if (c == ' ' || c == '\t') {
        // RFC 7468 permits spaces and tabs at the end of a line.
        int next = i + 1;
        while (next < encoded.length() && (encoded.charAt(next) == ' '
            || encoded.charAt(next) == '\t')) {
          next++;
        }
        if (next == encoded.length() || (encoded.charAt(next) != '\r'
            && encoded.charAt(next) != '\n')) {
          throw new IllegalArgumentException("payload contains a non-base64 character");
        }
        i = next - 1;
      } else if (!StringUtil.isAsciiLetter(c) && !StringUtil.isAsciiDigit(c) && c != '=') {
        // RFC 4648: the letters and digits are shared by both alphabets.
        throw new IllegalArgumentException("payload contains a non-base64 character");
      }
    }
    if (standardOnly && urlOnly) {
      throw new IllegalArgumentException("payload mixes base64 and base64url alphabets");
    }
    if (wrapped && urlOnly) {
      throw new IllegalArgumentException("wrapped base64url payloads are not supported");
    }
    if (urlOnly) {
      return Base64.getUrlDecoder().decode(encoded);
    }
    if (wrapped) {
      return Base64.getMimeDecoder().decode(encoded);
    }
    return Base64.getDecoder().decode(encoded);
  }

  /**
   * Removes quoted-printable soft line breaks that continue the payload.
   *
   * @param encoded The payload characters.
   * @return The payload without {@code =} plus CRLF or LF where more payload follows.
   */
  private String withoutSoftLineBreaks(CharSequence encoded) {
    final StringBuilder out = new StringBuilder(encoded.length());
    for (int i = 0; i < encoded.length(); i++) {
      final char c = encoded.charAt(i);
      if (c == '=' && i + 1 < encoded.length()) {
        int next = i + 1;
        if (encoded.charAt(next) == '\r' && next + 1 < encoded.length()
            && encoded.charAt(next + 1) == '\n') {
          next += 2;
        } else if (encoded.charAt(next) == '\n') {
          next++;
        }
        if (next > i + 1 && next < encoded.length()) {
          i = next - 1;
          continue;
        }
      }
      out.append(c);
    }
    return out.toString();
  }

  /**
   * Reads the hexadecimal digit pairs of the payload.
   *
   * @param text The original text.
   * @return The decoded bytes, one for each pair.
   * @throws IllegalArgumentException Thrown if the payload holds a digit without a partner
   *         or a character that is not a digit, a {@code 0x} prefix, a separator or a line
   *         break.
   */
  private byte[] decodeHex(CharSequence text) {
    final int end = payload.getEnd();
    final byte[] bytes = new byte[payload.length() / 2];
    int count = 0;
    int i = payload.getStart();
    while (i < end) {
      final char c = text.charAt(i);
      if (c == '0' && i + 3 < end && (text.charAt(i + 1) == 'x' || text.charAt(i + 1) == 'X')
          && HexDumpScanner.hexValue(text.charAt(i + 2)) >= 0
          && HexDumpScanner.hexValue(text.charAt(i + 3)) >= 0) {
        i += 2;
        continue;
      }
      final int high = HexDumpScanner.hexValue(c);
      if (high < 0) {
        requireHexSeparator(c);
        i++;
        continue;
      }
      final int low = i + 1 < end ? HexDumpScanner.hexValue(text.charAt(i + 1)) : -1;
      if (low < 0) {
        if (i + 1 < end) {
          requireHexSeparator(text.charAt(i + 1));
        }
        throw new IllegalArgumentException("payload contains an unpaired hex digit");
      }
      bytes[count++] = (byte) (high << 4 | low);
      i += 2;
    }
    return Arrays.copyOf(bytes, count);
  }

  /**
   * Checks a character between hex pairs.
   *
   * @param c The character.
   * @throws IllegalArgumentException Thrown if {@code c} is not a space, tab, colon, comma
   *         or line break.
   */
  private void requireHexSeparator(char c) {
    if (c != ' ' && c != ':' && c != ',' && c != '\t' && c != '\r' && c != '\n') {
      throw new IllegalArgumentException("payload contains a non-hex character");
    }
  }
}
