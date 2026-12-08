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
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.dl.vectors.OnnxTextEmbedderProvider;
import opennlp.tools.embeddings.TextEmbedderProvider;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Runs the provider selection example of the manual chapter {@code embeddings-openvino.xml},
 * with temporary directories in place of the model and installation directories of the chapter.
 * No OpenVINO installation is needed: selection does not load the library.
 */
class OpenVinoProviderSelectionExampleTest {

  @TempDir
  Path dir;

  @Test
  void aSpecThatNamesTheLibraryDirSelectsTheOpenVinoProvider() {
    final Path modelDir = dir.resolve("all-MiniLM-L6-v2");
    final String libraryDir = dir.resolve("openvino/runtime/lib/intel64").toString();

    final Providers<TextEmbedderProvider> providers = Providers.of(TextEmbedderProvider.class);
    final ProviderSpec spec = ProviderSpec.of(modelDir.resolve("model.onnx"),
        Map.of("vocabulary", "vocab.txt", "libraryDir", libraryDir));
    final TextEmbedderProvider provider = providers.select(spec);

    assertInstanceOf(OpenVinoTextEmbedderProvider.class, provider);
  }

  @Test
  void anOnnxSpecWithTheOptionsOfTheOnnxProviderOnlyStaysWithIt() {
    final ProviderSpec spec = ProviderSpec.of(dir.resolve("all-MiniLM-L6-v2/model.onnx"),
        Map.of("vocabulary", "vocab.txt"));
    assertInstanceOf(OnnxTextEmbedderProvider.class,
        Providers.of(TextEmbedderProvider.class).select(spec));
  }

  @Test
  void aMissingLibraryIsReportedByCreateWithTheSearchedLocation() throws IOException {
    final Path model = Files.writeString(dir.resolve("model.onnx"), "model");
    Files.writeString(dir.resolve("vocab.txt"), "[PAD]\n[UNK]\n[CLS]\n[SEP]\n");
    final Path libraryDir = dir.resolve("openvino/runtime/lib/intel64");
    final ProviderSpec spec = ProviderSpec.of(model,
        Map.of("vocabulary", "vocab.txt", "libraryDir", libraryDir.toString()));
    final IOException e = assertThrows(IOException.class,
        () -> Providers.of(TextEmbedderProvider.class).select(spec).create(spec));
    final String file = System.mapLibraryName(NativeLibraryLocator.C_LIBRARY);
    assertEquals("Cannot find the OpenVINO C library " + file + "; set the libraryDir option or "
        + "the environment variable OPENVINO_LIB_DIR, or run the OpenVINO setupvars script. "
        + "Searched: [" + libraryDir.resolve(file) + "]", e.getMessage());
  }
}
