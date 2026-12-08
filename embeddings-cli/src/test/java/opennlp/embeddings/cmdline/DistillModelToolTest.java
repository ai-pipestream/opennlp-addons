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
package opennlp.embeddings.cmdline;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.cmdline.TerminateToolException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The argument checks of {@link DistillModelTool}: each failure ends the tool with a
 * {@link TerminateToolException} whose exit code and message the user sees.
 */
class DistillModelToolTest {

  /**
   * Runs the tool and returns how it terminated.
   *
   * @param args The tool arguments.
   * @return The exception that ended the run.
   */
  private TerminateToolException terminate(String... args) {
    return assertThrows(TerminateToolException.class, () -> new DistillModelTool().run(args));
  }

  @Test
  void testRejectsAMissingTermFileBeforeTheTeacher(@TempDir Path dir) {
    final Path terms = dir.resolve("missing.tsv");

    final TerminateToolException e = terminate("-teacher", dir.toString(),
        "-out", dir.resolve("model").toString(), "-terms", terms.toString());

    assertEquals(-1, e.getCode());
    assertEquals("The term file does not exist! Path: " + terms.toAbsolutePath(), e.getMessage());
  }

  @Test
  void testRejectsATermFileThatIsADirectory(@TempDir Path dir) {
    final TerminateToolException e = terminate("-teacher", dir.toString(),
        "-out", dir.resolve("model").toString(), "-terms", dir.toString());

    assertEquals(-1, e.getCode());
    assertEquals("The term file is a directory! Path: " + dir.toAbsolutePath(), e.getMessage());
  }

  @Test
  void testRejectsATermFileThatIsNotUtf8(@TempDir Path dir) throws IOException {
    final Path terms = Files.write(dir.resolve("terms.tsv"), new byte[] {'t', 'e', 'a', '\n',
        (byte) 0xFF, (byte) 0xFE, '\n'});

    final TerminateToolException e = terminate("-teacher", dir.toString(),
        "-out", dir.resolve("model").toString(), "-terms", terms.toString());

    assertEquals(1, e.getCode());
    assertEquals("The term file is not valid UTF-8! Path: " + terms.toAbsolutePath(),
        e.getMessage());
  }

  @Test
  void testTermFileSkipsAByteOrderMark(@TempDir Path dir) throws IOException {
    final Path terms = Files.writeString(dir.resolve("terms.tsv"), "﻿\nalpha\n",
        StandardCharsets.UTF_8);

    assertEquals(List.of("alpha"), new DistillModelTool().readTerms(terms));
  }
}
