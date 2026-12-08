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
package opennlp.embeddings;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.embeddings.spi.TeacherEncoderProvider;
import opennlp.tools.embeddings.TextEmbedderProvider;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The providers the {@code embeddings} artifact brings with its two dependencies,
 * {@code embeddings-core} and {@code embeddings-onnx}, and the command line tools it leaves out.
 */
class DefaultEmbeddingProvidersTest {

  @Test
  void testInstallsTheStaticAndOnnxTextEmbedders() {
    final Providers<TextEmbedderProvider> embedders = Providers.of(TextEmbedderProvider.class);

    assertEquals("static", embedders.byName("static").orElseThrow().name());
    assertEquals("onnx", embedders.byName("onnx").orElseThrow().name());
    assertEquals(2, embedders.installed().size());
  }

  @Test
  void testInstallsTheOnnxTeacherEncoder(@TempDir Path dir) {
    final Providers<TeacherEncoderProvider> teachers = Providers.of(TeacherEncoderProvider.class);

    assertEquals("onnx", teachers.byName("onnx").orElseThrow().name());
    assertEquals(1, teachers.installed().size());
    assertEquals("onnx", teachers.select(ProviderSpec.of(dir.resolve("model.onnx"))).name());
  }

  /** Routing reads the spec alone, so it picks a provider before the model files exist. */
  @Test
  void testRoutesASpecByItsPathAndOptions(@TempDir Path dir) throws IOException {
    final Providers<TextEmbedderProvider> embedders = Providers.of(TextEmbedderProvider.class);

    assertEquals("onnx", embedders.select(ProviderSpec.of(dir.resolve("model.onnx"),
        Map.of("vocabulary", "vocab.txt"))).name());
    assertEquals("static", embedders.select(ProviderSpec.of(dir, Map.of())).name());
    Files.createFile(dir.resolve("model.safetensors"));
    Files.createFile(dir.resolve("config.json"));
    assertEquals("static", embedders.select(ProviderSpec.of(dir, Map.of())).name());
  }

  @Test
  void testLeavesTheCommandLineToolsOut() {
    assertThrows(ClassNotFoundException.class, () -> Class.forName(
        "opennlp.tools.cmdline.CmdLineTool", false, getClass().getClassLoader()));
    assertThrows(ClassNotFoundException.class, () -> Class.forName(
        "opennlp.embeddings.cmdline.CLI", false, getClass().getClassLoader()));
  }
}
