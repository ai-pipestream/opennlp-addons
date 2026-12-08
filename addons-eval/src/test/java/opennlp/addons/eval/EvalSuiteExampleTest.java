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
package opennlp.addons.eval;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the code examples of the add-on evaluation suite chapter and the module README.
 */
class EvalSuiteExampleTest {

  @Test
  void testLocatingTheData() {
    final Map<String, String> properties = Map.of("user.home", "/home/me");
    final Map<String, String> environment = Map.of("OPENNLP_ADDONS_EVAL_DIR", "/data/eval");

    final EvalData data = EvalData.resolve(properties::get, environment::get);
    final Path models = data.models();
    final Path treebank = data.dataset("ud");
    final Path chunker = data.model("en-chunker.bin");

    assertEquals(Path.of("/home/me", ".opennlp"), models);
    assertEquals(Path.of("/data/eval", "ud"), treebank);
    assertEquals(Path.of("/home/me", ".opennlp", "en-chunker.bin"), chunker);
  }

  @Test
  void testWritingAReport(@TempDir Path directory) throws IOException {
    final Path file = directory.resolve("ud.tsv");

    final EvalReport accuracy = EvalReport.atLeast("upos.accuracy", "ud", "bilstm", 0.9531, 0.85);
    final EvalReport time = EvalReport.atLeast("train.seconds", "ud", "bilstm", 812.5, 0.0);
    EvalReport.write(file, List.of(accuracy, time));

    assertTrue(accuracy.pass());
    assertEquals("PASS upos.accuracy on ud with bilstm: 0.9531 (threshold 0.8500)",
        accuracy.summary());
    assertEquals(List.of("metric\tdataset\tmodel\tvalue\tthreshold\tpass",
        "upos.accuracy\tud\tbilstm\t0.9531\t0.8500\ttrue",
        "train.seconds\tud\tbilstm\t812.5000\t0.0000\ttrue"),
        Files.readAllLines(file, StandardCharsets.UTF_8));
  }
}
