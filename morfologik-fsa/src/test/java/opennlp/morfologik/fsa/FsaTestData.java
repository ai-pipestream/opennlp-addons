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
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Base64;

import opennlp.morfologik.fsa.MorfologikDictionaryReader.BaseFormEncoding;

/** Builds small FSA5 automata and holds the dictionary fixtures of the reader tests. */
final class FsaTestData {

  /**
   * A CFSA2 dictionary of cat+A+NN, cats+B+NNS, dogs+B+NNS, mice+Douse+NN (SUFFIX encoder,
   * '+' separator, ISO-8859-1), built by morfologik's CFSA2Serializer.
   */
  static final String DICTIONARY_BASE64 =
      "XGZzYcYABxIAdXRtaWdkYVNEQkFvZWNzTitAXgMOHwYVw8TOzdHJzMHPzdHQcADMxc/RytHQ0GgAx8KRTxhLEQ==";

  /** The same dictionary serialized in the older FSA5 format. */
  static final String FSA5_DICTIONARY_BASE64 =
      "XGZzYQVfKwIAAABeBmPIAWQwAW0GaQZjBmUGKwZEBm8GdQZzBmUGKwZOBk4DAG8G"
          + "ZwZzBisGQgYrBk4GTgZTAwBhBnQGKxgCc2IBQfoA";

  /**
   * An unminimized FSA5 trie (SUFFIX encoder, '+' separator, UTF-8) of
   * Warszawa+A+subst:sg:nom:f, Warszawy+Ba+subst:sg:gen:f, mice+Douse+NN, lead+A+NN,
   * lead+A+VB, led+Bad+VBD, axes+B+NNS, axes+Cis+NNS, Häuser+Gaus+NN and the tagless xyz+A.
   */
  static final String UTF8_DICTIONARY_BASE64 =
      "XGZzYQVfKwIAAgBeUgpOAwBOMgArSgBzYgB1egBhkgBHqgArwgBy2gBl8gBzCgF1IgGkOgHDUgFm"
          + "AwA6ggFtmgFvsgFuygE64gFn+gFzEgI6KgJ0QgJzWgJicgJ1igJzogIrugJB0gIr6gJmAwA6GgNu"
          + "MgNlSgNnYgM6egNnkgNzqgM6wgN02gNz8gNiCgR1IgRzOgQrUgRhagRCggQrmgRhAAN5sgR3ygRh"
          + "+gR6EgVzKgVyQgVhWgVTAwBOigVOogUrugVTAwBO6gVOAgYrGgZzMgZpSgZC0AVDYgYregZzqgZl"
          + "wgZ42gZOAwBCAwBOCAdWIgcrOgdBagcrggdkmgdEAwBCygdW4gcr+gdkEghhKghCQggrWghhsAdk"
          + "cghlighOAwBO0ggr6ghlAglzGgl1MglvSglEYgkregllkgljqglpwglBAwAr8gl6Cgp5IgpIaAFX"
          + "cAVh8AZsuAht2Al4Ogo=";

  /**
   * An FSA5 trie (SUFFIX encoder, '+' separator, ISO-8859-2) of Polish entries:
   * Kraków+A+subst:sg:nom:m3, Krakowa+Dów+subst:sg:gen:m3, Łódź+A+subst:sg:nom:f,
   * Łodzi+Eódź+subst:sg:gen:f, żółw+A+subst:sg:nom:m2 and żółwia+C+subst:sg:gen:m2.
   */
  static final String LATIN2_DICTIONARY_BASE64 =
      "XGZzYQVfKwIAAgBeegwzAwBtMgA6SgBuYgBlegBnkgA6qgBnwgBz2gA68gB0CgFzIgFiOgF1UgFzagEr"
          + "ggF3mgHzsgFEygEr4gFh+gF3EgIzAwBtQgI6WgJtcgJvigJuogI6ugJn0gJz6gI6AgN0GgNzMgNiSgN1"
          + "YgNzegMrkgNBqgMrwgN32gNvKALz8gNrCgRhOgRyUgRmAwA6ggRumgRlsgRnygQ64gRn+gRzEgU6KgV0"
          + "QgVzWgVicgV1igVzogUrugW80gVk6gXzAgZFGgYrMgZpSgZ6YgZkegZmAwA6qgZtwgZv2gZu8gY6Cgdn"
          + "IgdzOgc6Ugd0agdzggdimgd1sgdzygcr4gdB+gcrEgi8KghkQghvkAbzWggyAwBtogg6ught0ghv6ghu"
          + "Agk6GglnMglzSgk6Ygl0eglzkgliqgl1wglz2gkr8glBCgoyAwBtOgo6Ugpuagplggpnmgo6sgpnygpz"
          + "4go6+gp0EgtzKgtiQgt1WgtzcgsrigtDogsrugth0gsrIApp6gt3AgyzMgzzSgxLaASjcAi/Ygw=";

  /**
   * An FSA5 trie (SUFFIX encoder, '+' separator, windows-1251) of Russian entries:
   * Москва+A+subst:sg:nom:f, Москвы+Bа+subst:sg:gen:f, ёж+A+NN and ежи+Dёж+NNS.
   */
  static final String CP1251_DICTIONARY_BASE64 =
      "XGZzYQVfKwIAAgBeigVOAwBOMgArSgBBYgAregDmkgBmAwA6wgBt2gBv8gBuCgE6IgFnOgFzUgE6agF0"
          + "ggFzmgFisgF1ygFz4gEr+gFBEgIrKgJmAwA6WgJucgJligJnogI6ugJn0gJz6gI6AgN0GgNzMgNiSgN1"
          + "YgNzegMrkgPgqgNCwgMr2gPgQAL78gPiCgTqOgTxUgTuagRTAwBOmgROsgQrygTm4gS4+gREEgUrKgXo"
          + "QgXmWgW4qADMgATlcgU=";

  /**
   * An FSA5 trie (SUFFIX encoder, '+' separator, UTF-8) of proper nouns whose case mapping needs
   * code points, each with the control A and the tag NNP: {@link #DESERET}, written with
   * supplementary characters, {@link #DZAKARTA}, which starts with the title-case digraph
   * U+01C5, and Istanbul.
   */
  static final String UNICODE_DICTIONARY_BASE64 =
      "XGZzYQVfKwIAAgBeugVQAwBOMgBOSgArYgBBegArkgBsqgB1wgBi2gBu8gBhCgF0IgFzOgFQAwBOagFO"
          + "ggErmgFBsgErygFh4gF0+gFyEgJhKgJrQgJhWgKFcgJQAwBOogJOugIr0gJB6gIrAgO7GgOQMgOQSgPw"
          + "YgOvegOQkgOQqgPwwgOJ2gOR8gOQCgTwIgSoOgSQUgSQagTwggSFmgSRsgSQygTw4gSv+gSQEgWQKgXw"
          + "QgWUWgWQcgWQigVJUAHHiALwogU=";

  /** The Deseret alphabet's name for itself, U+10414 U+1042F U+10445 U+10428 U+10449 U+1042F U+1043B. */
  static final String DESERET = "\uD801\uDC14\uD801\uDC2F\uD801\uDC45\uD801\uDC28\uD801\uDC49"
      + "\uD801\uDC2F\uD801\uDC3B";

  /** Croatian for Jakarta, spelled with the title-case digraph U+01C5. */
  static final String DZAKARTA = "\u01c5akarta";

  /**
   * An FSA5 trie (SUFFIX encoder, '+' separator, UTF-8) of can't+A+MD and office+A+NN, spelled
   * with ASCII only, for the input conversion of {@link #CONVERSION_INFO}.
   */
  static final String CONVERSION_DICTIONARY_BASE64 =
      "XGZzYQVfKwIAAgBe+gFEAwBNMgArSgBBYgAregB0kgAnqgBuwgBh2gBOAwBOCgErIgFBOgErUgFlagFj"
          + "ggFpmgFmsgFmygFj8ABv4gE=";

  /**
   * The {@code .info} metadata of {@link #CONVERSION_DICTIONARY_BASE64}: it expands the
   * ligature U+FB03 to ffi and turns the apostrophe U+2019 into an ASCII apostrophe.
   */
  static final String CONVERSION_INFO = "fsa.dict.separator=+\n"
      + "fsa.dict.encoding=UTF-8\n"
      + "fsa.dict.encoder=SUFFIX\n"
      + "fsa.dict.input-conversion=\\uFB03 ffi, \\u2019 '\n";

  /** The {@code .info} metadata of {@link #LATIN2_DICTIONARY_BASE64}. */
  static final String LATIN2_INFO =
      "fsa.dict.separator=+\nfsa.dict.encoding=ISO-8859-2\nfsa.dict.encoder=SUFFIX\n";

  /** The {@code .info} metadata of {@link #CP1251_DICTIONARY_BASE64}. */
  static final String CP1251_INFO =
      "fsa.dict.separator=+\nfsa.dict.encoding=windows-1251\nfsa.dict.encoder=SUFFIX\n";

  /** The {@code .info} metadata of {@link #DICTIONARY_BASE64}. */
  static final String ISO_INFO =
      "fsa.dict.separator=+\nfsa.dict.encoding=ISO-8859-1\nfsa.dict.encoder=SUFFIX\n";

  /** The {@code .info} metadata of {@link #UTF8_DICTIONARY_BASE64}. */
  static final String UTF8_INFO =
      "fsa.dict.separator=+\nfsa.dict.encoding=UTF-8\nfsa.dict.encoder=SUFFIX\n";

  /**
   * Dictionaries of cats, dogs and mice with the lemmas cat, dog and mouse under the tag NN
   * (UTF-8), built by Morfologik 2.2.0 with 'B' as the field separator for each encoder and
   * serializer. The removal count 1 is the control byte 'B', so control bytes equal the
   * separator.
   */
  enum SeparatorControlFixture {
    SUFFIX_FSA5(BaseFormEncoding.SUFFIX,
        "XGZzYQVfKwIAAABeBmOIAWQwAW0GaQZjBmUGQgZEBm8GdQZzBmUGQgZOBk4DAG8GZwZzBkIGQvoA"
        + "YQZ0UgE="),
    SUFFIX_CFSA2(BaseFormEncoding.SUFFIX,
        "XGZzYcYABw8AdXRtaWdkYURzb2VjTkJAXgMMGwYVw8TMy87IysHJy87NbQDKxcnOThHHQhc="),
    PREFIX_FSA5(BaseFormEncoding.PREFIX,
        "XGZzYQVfKwIAAABeBmOoAWRAAW0GaQZjBmUGQgZBBkQGbwZ1BnMGZQZCBk4GTgMAbwZnBnMGQgZB"
        + "BkIKAWEGdGIB"),
    PREFIX_CFSA2(BaseFormEncoding.PREFIX,
        "XGZzYcYABxAAdXRtaWdkYURzb2VjTkFCQF4DDB0GFsPEzMvPzsjKwcnLz81tAMrFyc/OTxLHQhg="),
    INFIX_FSA5(BaseFormEncoding.INFIX,
        "XGZzYQVfKwIAAABeBmPIAWRQAW0GaQZjBmUGQgZBBkEGRAZvBnUGcwZlBkIGTgZOAwBvBmcGcwZC"
        + "BkEGQQZCGgFhBnRyAQ=="),
    INFIX_CFSA2(BaseFormEncoding.INFIX,
        "XGZzYcYABxAAdXRtaWdkYURzb2VjTkJBQF4DDB8GF8PEzMvOz8/IysHJy87NbQDKxcnOz89OE8dC"
        + "GQ=="),
    NONE_FSA5(BaseFormEncoding.NONE,
        "XGZzYQVfKwIAAABeBmOoAWQwAW0GaQZjBmUGQgZtBm8GdQZzBmUGQgZOBk4DAG8GZwZzBkIGZAZv"
        + "Bmf6AGEGdAZzBkIGYwZhBnT6AA=="),
    NONE_CFSA2(BaseFormEncoding.NONE,
        "XGZzYcYABw4AdWl0bWdlZGFOc29jQkBeAwwdBxXEwszGzcTLwcrGzclpAMvFys3Hy0URyMPKzczI"
        + "QxE=");

    private final BaseFormEncoding encoding;
    private final String base64;

    /**
     * Stores a fixture.
     *
     * @param encoding The encoder.
     * @param base64 The serialized automaton.
     */
    SeparatorControlFixture(BaseFormEncoding encoding, String base64) {
      this.encoding = encoding;
      this.base64 = base64;
    }

    /** {@return the encoder} */
    BaseFormEncoding encoding() {
      return encoding;
    }

    /** {@return the serialized automaton} */
    String base64() {
      return base64;
    }

    /** {@return the {@code .info} metadata} */
    String info() {
      return "fsa.dict.separator=B\nfsa.dict.encoding=UTF-8\nfsa.dict.encoder=" + encoding + "\n";
    }
  }

  /**
   * Dictionaries serialized with Morfologik 2.2.0 (SUFFIX encoder, '+' separator, UTF-8), with
   * and without the NUMBERS flag. Each 14-character combination of x and y is a stem, with the
   * entries stem+s+B+NN, stem+s+B-alt+NN and stem+s+B+VB, so all four automata accept 49,152
   * sequences.
   */
  enum ExpansionFixture {
    FSA5("XGZzYQVfKwIAAABeBnhQAHkGeHgAeQZ4oAB5BnjIAHkGePAAeQZ4GAF5BnhAAXkGeGgBeQZ4kAF5Bni4"
        + "AXkGeOABeQZ4CAJ5BngwAnkGeFgCeQZzBisGQgYrGAMtBmEGbAZ0BisGTgZOAwBOAANWBkIDAA=="),
    CFSA2("XGZzYcYABwwAdHNsYVYtQk4reXhAXgOLyovKi8qLyovKi8qLyovKi8qLyovKi8qLyovKwsnHCSzG"
        + "xMPBychoAAgqxWcA"),
    FSA5_NUMBERS("XGZzYQVfKyIAAAAAAAAAXgYAwHiAAHkGAGB4uAB5BgAwePAAeQYAGHgoAXkGAAx4YAF5BgAG"
        + "eJgBeQYAA3jQAXkGgAF4CAJ5BsAAeEACeQZgAHh4AnkGMAB4sAJ5BhgAeOgCeQYMAHggA3kGBgB4WAN5"
        + "BgMAcwYDACsGAwBCBgMAK7gELQYBAGEGAQBsBgEAdAYBACsGAQBOBgEATgMAAgBOkARWBgEAQgMA"),
    CFSA2_NUMBERS("XGZzYcYBBwwAdHNsYVYtQk4reXgAQF4EgIADi8qAwAGLyoBgi8qAMIvKgBiLyoAMi8qA"
        + "BovKgAOLysABi8pgi8owi8oYi8oMi8oGi8oDwgPJA8cDCVDGAcQBwwHBAckByAFoAAIITcUBZwA=");

    private final String base64;

    /**
     * Stores a serialized test automaton.
     *
     * @param base64 The Base64 data.
     */
    ExpansionFixture(String base64) {
      this.base64 = base64;
    }

    /** {@return the serialized automaton} */
    String base64() {
      return base64;
    }
  }

  private static final byte[] HEADER = {
      '\\', 'f', 's', 'a', 0x05, '_', '+', 0x01, 0, 0x02, 0, 0x06
  };

  /** Prevents utility-class instantiation. */
  private FsaTestData() {
  }

  /**
   * Opens a base64 fixture.
   *
   * @param base64 The fixture.
   * @return A stream over the decoded bytes.
   */
  static InputStream stream(String base64) {
    return new ByteArrayInputStream(Base64.getDecoder().decode(base64));
  }

  /**
   * Reads a dictionary fixture for lookup.
   *
   * @param base64 The automaton fixture.
   * @param info The {@code .info} metadata text.
   * @return The dictionary.
   * @throws IOException Thrown if the fixture cannot be read.
   */
  static MorfologikDictionary dictionary(String base64, String info) throws IOException {
    return MorfologikDictionary.read(stream(base64), info(info));
  }

  /**
   * Opens {@code .info} metadata.
   *
   * @param properties The metadata text.
   * @return A stream over its UTF-8 bytes.
   */
  static InputStream info(String properties) {
    return new ByteArrayInputStream(properties.getBytes(StandardCharsets.UTF_8));
  }

  /**
   * Builds an automaton accepting one non-empty byte sequence.
   *
   * @param labels The accepted bytes.
   * @return The serialized FSA5 automaton.
   * @throws IllegalArgumentException If labels is null or empty.
   */
  static byte[] singleSequence(byte[] labels) {
    if (labels == null || labels.length == 0) {
      throw new IllegalArgumentException("labels must not be null or empty");
    }
    final byte[] out = Arrays.copyOf(HEADER, HEADER.length + labels.length * 2);
    for (int i = 0; i < labels.length; i++) {
      out[HEADER.length + i * 2] = labels[i];
      out[HEADER.length + i * 2 + 1] = (byte) (i == labels.length - 1 ? 0x03 : 0x06);
    }
    return out;
  }

  /**
   * Builds a CFSA2 automaton accepting one non-empty sequence.
   *
   * @param labels The accepted bytes.
   * @return The serialized automaton.
   * @throws IllegalArgumentException If labels is null or empty.
   */
  static byte[] singleCfsaSequence(byte[] labels) {
    if (labels == null || labels.length == 0) {
      throw new IllegalArgumentException("labels must not be null or empty");
    }
    final byte[] header = {'\\', 'f', 's', 'a', (byte) 0xc6, 0, 7, 0, (byte) 0xc0, '^'};
    final byte[] out = Arrays.copyOf(header, header.length + labels.length * 2 + 1);
    for (int i = 0; i < labels.length; i++) {
      out[header.length + i * 2] = (byte) (i == labels.length - 1 ? 0x60 : 0xc0);
      out[header.length + i * 2 + 1] = labels[i];
    }
    return out;
  }
}
