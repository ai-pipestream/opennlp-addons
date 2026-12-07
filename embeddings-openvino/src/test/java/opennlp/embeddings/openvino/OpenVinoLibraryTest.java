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
package opennlp.embeddings.openvino;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OpenVinoLibraryTest {

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "0|OK",
      "-1|GENERAL_ERROR",
      "-5|NOT_FOUND",
      "-14|INVALID_C_PARAM",
      "-17|UNKNOW_EXCEPTION",
      "-18|unknown status",
      "3|unknown status"})
  void failuresNameTheFunctionAndTheStatus(final int status, final String name) {
    assertEquals("ov_infer_request_infer failed with status " + status + " (" + name + ")",
        OpenVinoLibrary.failure("ov_infer_request_infer", status, ""));
  }

  @Test
  void failuresAppendTheLastErrorMessage() {
    assertEquals("ov_core_create failed with status -1 (GENERAL_ERROR): no plugins",
        OpenVinoLibrary.failure("ov_core_create", -1, "no plugins"));
  }

  @Test
  void aFileThatIsNotALibraryCannotBeLoaded(@TempDir final Path dir) throws IOException {
    final Path file = Files.writeString(dir.resolve(System.mapLibraryName("openvino_c")), "text");
    final IOException e = assertThrows(IOException.class, () -> OpenVinoLibrary.load(file));
    assertTrue(e.getMessage().startsWith("Cannot load the native library " + file + ": "),
        e.getMessage());
  }
}
