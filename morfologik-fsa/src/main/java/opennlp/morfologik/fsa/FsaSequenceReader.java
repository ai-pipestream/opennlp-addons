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
import java.util.function.Consumer;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;

/**
 * Enumerates the byte sequences accepted by a Morfologik finite-state automaton, independent of
 * which on-disk format encodes it. Both Morfologik automaton formats are read: FSA5 (version
 * {@code 0x05}, see {@link FSA5Reader}) and CFSA2 (version {@code 0xc6}, see
 * {@link CFSA2Reader}). A Morfologik dictionary is such an automaton whose sequences are
 * {@code form SEP encodedBase SEP tag}; {@link MorfologikDictionary} decodes them.
 *
 * <p>Thread safety is implementation specific.</p>
 *
 * @since 3.0.0
 */
public interface FsaSequenceReader {

  /** Version byte of the FSA5 format. */
  int VERSION_FSA5 = 0x05;

  /** Version byte of the CFSA2 format. */
  int VERSION_CFSA2 = 0xc6;

  /**
   * Passes every accepted byte sequence to {@code action}, in the automaton's stored order. Each
   * sequence is a fresh array owned by the callee.
   *
   * @param action The action to run for each accepted sequence. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code action} is {@code null}.
   */
  void forEachSequence(Consumer<byte[]> action);

  /**
   * Passes the remainder of every accepted byte sequence that starts with {@code prefix} to
   * {@code action}, in the automaton's stored order. Each remainder is a fresh array owned by
   * the callee; it is empty when {@code prefix} itself is accepted. The prefix is walked arc by
   * arc, so the cost depends on the prefix and the matching sequences, not on the size of the
   * automaton.
   *
   * @param prefix The leading bytes of the sequences to pass. Must not be {@code null} or
   *               empty.
   * @param action The action to run for each remainder. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code prefix} is {@code null} or empty, or
   *         {@code action} is {@code null}.
   */
  void forEachSuffix(byte[] prefix, Consumer<byte[]> action);

  /**
   * Reads an FSA5 or CFSA2 automaton, choosing the format by the version byte. The stream is
   * read to its end and not closed.
   *
   * @param in The automaton bytes, referenced by an open {@link InputStream}. Must not be
   *           {@code null}.
   * @return A reader over the automaton.
   * @throws IllegalArgumentException Thrown if {@code in} is {@code null}.
   * @throws InvalidFormatException Thrown if the bytes are not an FSA5 or CFSA2 automaton, or
   *         reachable nodes are malformed.
   * @throws IOException Thrown if reading fails.
   */
  static FsaSequenceReader read(InputStream in) throws IOException {
    ParamChecks.requireNonNullArg(in, "in");
    final byte[] bytes = in.readAllBytes();
    final int version = FsaFormat.version(bytes);
    return switch (version) {
      case VERSION_CFSA2 -> CFSA2Reader.fromBytes(bytes);
      case VERSION_FSA5 -> FSA5Reader.fromBytes(bytes);
      default -> throw new InvalidFormatException("unsupported FSA version 0x"
          + Integer.toHexString(version) + "; only FSA5 (0x05) and CFSA2 (0xc6) are read");
    };
  }
}
