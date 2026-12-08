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
package opennlp.embeddings.corpus;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.StringUtil;

/**
 * Reads the lines of a UTF-8 interchange file the way every reader of this package does: a
 * byte order mark at the start of the file is dropped, lines that are
 * {@link StringUtil#isUnicodeBlank(CharSequence) blank} are skipped, and malformed UTF-8 is
 * reported as an {@link InvalidFormatException}. Lines end at a line feed, a carriage return,
 * or both, as {@link BufferedReader#readLine()} splits them.
 */
final class InterchangeLines {

  /** Receives the non-blank lines of a file. */
  @FunctionalInterface
  interface LineHandler {

    /**
     * Handles one non-blank line.
     *
     * @param line       The line without its terminator.
     * @param lineNumber The line's number, counted from 1 and including skipped lines.
     * @throws InvalidFormatException Thrown if the line is malformed.
     */
    void accept(String line, int lineNumber) throws InvalidFormatException;
  }

  /** Not instantiable. */
  private InterchangeLines() {
  }

  /**
   * Passes every non-blank line of a UTF-8 file to a handler, in file order.
   *
   * @param file    The file to read.
   * @param handler Receives each non-blank line.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if the file is not valid UTF-8 or the handler rejects
   *     a line.
   */
  static void read(Path file, LineHandler handler) throws IOException {
    try (BufferedReader in = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
      String line = in.readLine();
      if (line != null) {
        line = StringUtil.stripByteOrderMark(line);
      }
      int lineNumber = 0;
      while (line != null) {
        lineNumber++;
        if (!StringUtil.isUnicodeBlank(line)) {
          handler.accept(line, lineNumber);
        }
        line = in.readLine();
      }
    } catch (CharacterCodingException e) {
      throw new InvalidFormatException("Invalid UTF-8 in " + file, e);
    }
  }
}
