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

import opennlp.tools.util.InvalidFormatException;

/** Byte-level checks shared by the readers of the FSA5 and CFSA2 automaton formats. */
final class FsaFormat {

  /** The ASCII signature every Morfologik automaton starts with, as the FSA header defines it. */
  private static final byte[] SIGNATURE = {'\\', 'f', 's', 'a'};

  /** Prevents utility-class instantiation. */
  private FsaFormat() {
  }

  /**
   * Reads the version byte that follows the {@code \fsa} signature.
   *
   * @param bytes The whole automaton.
   * @return The unsigned version byte.
   * @throws InvalidFormatException Thrown if the signature or the version byte is missing.
   */
  static int version(byte[] bytes) throws InvalidFormatException {
    boolean valid = bytes.length > SIGNATURE.length;
    for (int i = 0; valid && i < SIGNATURE.length; i++) {
      valid = bytes[i] == SIGNATURE[i];
    }
    if (!valid) {
      throw new InvalidFormatException("not an FSA automaton: bad magic header");
    }
    return bytes[SIGNATURE.length] & 0xff;
  }

  /**
   * Checks a byte range before encoded data is accessed.
   *
   * @param offset The starting offset.
   * @param length The required byte count.
   * @param limit The data length.
   * @throws IllegalArgumentException Thrown if the range is outside the data.
   */
  static void requireRange(int offset, int length, int limit) {
    if (offset < 0 || length < 0 || offset > limit - length) {
      throw new IllegalArgumentException(
          "FSA byte range outside data: " + offset + ", length " + length);
    }
  }
}
