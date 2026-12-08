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
import java.net.URLClassLoader;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.embeddings.spi.TeacherEncoderProvider;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the distillation listings of the manual that need no ONNX Runtime, with a lookup teacher
 * in place of a transformer. Each test holds its listing between the setup and the checks.
 */
class DistillationManualExamplesTest {

  /**
   * The listing that distills through a provider lookup of the application's own class loader,
   * collects the progress lines, and reads the result.
   */
  @Test
  void testDistillsThroughTheProvidersOfAClassLoader(@TempDir Path dir) throws IOException {
    final Path teacher = DistillationFixtures.writeWordpieceTeacher(dir.resolve("teacher"),
        List.of("coffee", "espresso", "tea", "history", "water", "milk"));
    FakeTeacherEncoderProvider.install(teacher,
        new LookupTeacherEncoder(DistillationFixtures.gaussianTable(10, 4, 5)));
    final Path output = dir.resolve("static-model");
    try (URLClassLoader pluginLoader =
             FakeTeacherEncoderProvider.serviceClassLoader(dir.resolve("plugin"))) {

      final Providers<TeacherEncoderProvider> encoders =
          Providers.of(TeacherEncoderProvider.class, pluginLoader);
      final List<String> messages = new ArrayList<>();
      final ModelDistiller distiller = new ModelDistiller(256, messages::add, encoders);
      final ModelDistiller.Result result = distiller.distill(teacher, output);
      final int rows = result.vocabularySize() + result.termCount();
      final double kept = result.explainedVarianceRatio();

      assertEquals(8, rows);
      assertEquals(4, result.teacherDimension());
      assertEquals(4, result.dimension());
      assertEquals(1, kept, 1e-6);
      assertEquals(List.of(
          "Encoding 8 vocabulary tokens of " + teacher + " through its ONNX graph",
          "Encoded 8 / 8 vocabulary tokens",
          "Reducing 8 x 4 to 4 principal components",
          "Writing and verifying the model directory " + output), messages);
    }
  }

  /** The listing that completes a directory Model2Vec wrote and loads it. */
  @Test
  void testAssemblesAModel2VecDirectory(@TempDir Path dir) throws IOException {
    final Path directory = ModelAssemblerTest.writeWordpieceDistillation(dir);

    final ModelAssembler.Result assembled = ModelAssembler.assemble(directory);
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(directory);

    assertEquals("WordPiece", assembled.family());
    assertTrue(assembled.wroteVocabulary());
    assertTrue(assembled.wroteTokenizerConfig());
    assertEquals(3, model.dimension());
    assertEquals(5, model.vocabularySize());
  }
}
