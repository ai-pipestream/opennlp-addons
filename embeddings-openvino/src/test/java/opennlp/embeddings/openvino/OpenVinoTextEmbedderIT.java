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
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.dl.vectors.OnnxTextEmbedderProvider;
import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.embeddings.TextEmbedderProvider;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the provider against an installed OpenVINO runtime and a local sentence-transformers
 * model, and compares its vectors with those of the {@code onnx} provider of OpenNLP core. The
 * tests are skipped unless the OpenVINO C library is found and the system property
 * {@value #MODEL_DIR_PROPERTY} names a directory with {@code model.onnx} and {@code vocab.txt}, a
 * mean-pooled uncased model such as all-MiniLM-L6-v2. An IR conversion of the same model in
 * {@code model.xml} is tested as well if it is present.
 */
class OpenVinoTextEmbedderIT {

  /** The system property that names the model directory. */
  static final String MODEL_DIR_PROPERTY = "openvino.test.modelDir";

  private static final String ONNX_MODEL = "model.onnx";
  private static final String IR_MODEL = "model.xml";
  private static final String VOCABULARY = "vocab.txt";
  private static final double MIN_COSINE = 0.9999;
  private static final List<String> TEXTS = List.of(
      "The quick brown fox jumps over the lazy dog.",
      "",
      "OpenVINO runs the encoder in the JVM process.",
      "Café crème, naïve résumé and über-long compounds.",
      "A",
      "Sentence embeddings place similar meanings close together, so a search can find "
          + "passages that share no words with the query. ".repeat(40));

  private static Path modelDir;

  @BeforeAll
  static void requireRuntimeAndModel() {
    final String property = System.getProperty(MODEL_DIR_PROPERTY);
    Assumptions.assumeTrue(property != null, MODEL_DIR_PROPERTY + " is not set");
    modelDir = Path.of(property);
    Assumptions.assumeTrue(Files.isRegularFile(modelDir.resolve(ONNX_MODEL)),
        "no " + ONNX_MODEL + " in " + modelDir);
    Assumptions.assumeTrue(NativeLibraryLocator.system().locate(null).isPresent(),
        "the OpenVINO C library is not found");
  }

  private static ProviderSpec spec(final String model, final String... options) {
    final Map<String, String> map = new HashMap<>();
    map.put(OpenVinoTextEmbedderProvider.VOCABULARY_OPTION, VOCABULARY);
    for (int i = 0; i < options.length; i += 2) {
      map.put(options[i], options[i + 1]);
    }
    return ProviderSpec.of(modelDir.resolve(model), map);
  }

  private static ProviderSpec onnxSpec(final ProviderSpec spec) {
    final Map<String, String> map = new HashMap<>(spec.options());
    map.remove(OpenVinoTextEmbedderProvider.DEVICE_OPTION);
    map.remove(OpenVinoTextEmbedderProvider.INFERENCE_PRECISION_OPTION);
    return ProviderSpec.of(modelDir.resolve(ONNX_MODEL), map);
  }

  private static double cosine(final float[] a, final float[] b) {
    double dot = 0;
    double normA = 0;
    double normB = 0;
    for (int i = 0; i < a.length; i++) {
      dot += (double) a[i] * b[i];
      normA += (double) a[i] * a[i];
      normB += (double) b[i] * b[i];
    }
    return dot / Math.sqrt(normA * normB);
  }

  private static void assertParity(final float[][] expected, final float[][] actual,
      final double minCosine) {
    assertEquals(expected.length, actual.length);
    for (int i = 0; i < expected.length; i++) {
      assertEquals(expected[i].length, actual[i].length);
      final double cosine = cosine(expected[i], actual[i]);
      assertTrue(cosine > minCosine, "text " + i + " has cosine " + cosine);
    }
  }

  @ParameterizedTest
  @CsvSource({
      "model.onnx, mean, true, f32, 0.9999999",
      "model.onnx, cls, true, f32, 0.9999999",
      "model.onnx, mean, false, f32, 0.9999999",
      "model.xml, mean, true, f32, 0.9999999",
      "model.xml, cls, false, f32, 0.9999999",
      "model.onnx, mean, true, , 0.9999",
      "model.xml, cls, true, , 0.9999"})
  void matchesTheOnnxProvider(final String model, final String pooling, final String normalize,
      final String precision, final double minCosine) throws IOException {
    Assumptions.assumeTrue(Files.isRegularFile(modelDir.resolve(model)), "no " + model);
    final ProviderSpec spec = precision == null
        ? spec(model, OpenVinoTextEmbedderProvider.POOLING_OPTION, pooling,
            OpenVinoTextEmbedderProvider.NORMALIZE_OPTION, normalize)
        : spec(model, OpenVinoTextEmbedderProvider.POOLING_OPTION, pooling,
            OpenVinoTextEmbedderProvider.NORMALIZE_OPTION, normalize,
            OpenVinoTextEmbedderProvider.INFERENCE_PRECISION_OPTION, precision);
    try (TextEmbedder openVino = new OpenVinoTextEmbedderProvider().create(spec);
         TextEmbedder onnx = new OnnxTextEmbedderProvider().create(onnxSpec(spec))) {
      assertEquals(onnx.dimension(), openVino.dimension());
      final float[][] expected = onnx.embedAll(TEXTS);
      assertParity(expected, openVino.embedAll(TEXTS), minCosine);
      final float[][] single = new float[TEXTS.size()][];
      for (int i = 0; i < single.length; i++) {
        single[i] = openVino.embed(TEXTS.get(i));
      }
      assertParity(expected, single, minCosine);
      if (Boolean.parseBoolean(normalize)) {
        for (final float[] vector : single) {
          assertEquals(1.0, Math.sqrt(dot(vector, vector)), 1e-5);
        }
      }
    }
  }

  private static double dot(final float[] a, final float[] b) {
    double sum = 0;
    for (int i = 0; i < a.length; i++) {
      sum += (double) a[i] * b[i];
    }
    return sum;
  }

  @ParameterizedTest
  @ValueSource(strings = {"exact_length", "longest", "max_length", "AUTO"})
  void everyPaddingGivesTheSameVectors(final String padding) throws IOException {
    final ProviderSpec spec = spec(ONNX_MODEL, OpenVinoTextEmbedderProvider.PADDING_OPTION,
        padding, OpenVinoTextEmbedderProvider.MAX_LENGTH_OPTION, "64");
    try (TextEmbedder openVino = new OpenVinoTextEmbedderProvider().create(spec);
         TextEmbedder onnx = new OnnxTextEmbedderProvider().create(onnxSpec(spec))) {
      assertParity(onnx.embedAll(TEXTS), openVino.embedAll(TEXTS), MIN_COSINE);
    }
  }

  @Test
  void concurrentCallsMatchSequentialCalls() throws Exception {
    try (TextEmbedder embedder = new OpenVinoTextEmbedderProvider().create(spec(ONNX_MODEL))) {
      final float[][] expected = embedder.embedAll(TEXTS);
      final ExecutorService executor = Executors.newFixedThreadPool(4);
      try {
        final List<Future<float[]>> futures = new ArrayList<>();
        for (int round = 0; round < 8; round++) {
          for (final String text : TEXTS) {
            futures.add(executor.submit(() -> embedder.embed(text)));
          }
        }
        for (int i = 0; i < futures.size(); i++) {
          final double cosine = cosine(expected[i % TEXTS.size()], futures.get(i).get());
          assertTrue(cosine > MIN_COSINE, "call " + i + " has cosine " + cosine);
        }
      } finally {
        executor.shutdown();
      }
    }
  }

  @Test
  void closeIsIdempotentAndEndsUse() throws IOException {
    final TextEmbedder embedder = new OpenVinoTextEmbedderProvider().create(spec(ONNX_MODEL));
    assertEquals(384, embedder.embed("open").length);
    embedder.close();
    embedder.close();
    final IllegalStateException e =
        assertThrows(IllegalStateException.class, () -> embedder.embed("closed"));
    assertEquals("The embedder is closed", e.getMessage());
    assertThrows(IllegalStateException.class, () -> embedder.embedAll(List.of("closed")));
  }

  @Test
  void anUnknownDeviceNamesTheFailedCall() {
    final IOException e = assertThrows(IOException.class, () -> new OpenVinoTextEmbedderProvider()
        .create(spec(ONNX_MODEL, OpenVinoTextEmbedderProvider.DEVICE_OPTION, "NO_SUCH_DEVICE")));
    assertTrue(e.getMessage().startsWith("Cannot load the model " + modelDir.resolve(ONNX_MODEL)
        + " on the OpenVINO device NO_SUCH_DEVICE: ov_core_compile_model_from_file failed with "
        + "status "), e.getMessage());
    assertInstanceOf(IllegalStateException.class, e.getCause());
  }

  @Test
  void theOnnxProviderWinsUnlessThisProviderIsPinned() {
    final ClassLoader loader = getClass().getClassLoader();
    final ProviderSpec onnx = spec(ONNX_MODEL);
    final Providers<TextEmbedderProvider> unpinned =
        Providers.of(TextEmbedderProvider.class, loader, key -> null);
    assertInstanceOf(OnnxTextEmbedderProvider.class, unpinned.select(onnx));
    assertInstanceOf(OpenVinoTextEmbedderProvider.class,
        unpinned.select(ProviderSpec.of(modelDir.resolve(IR_MODEL), onnx.options())));
    final Providers<TextEmbedderProvider> pinned = Providers.of(TextEmbedderProvider.class,
        loader, key -> key.equals(unpinned.configurationKey())
            ? OpenVinoTextEmbedderProvider.NAME : null);
    assertInstanceOf(OpenVinoTextEmbedderProvider.class, pinned.select(onnx));
  }

  @Test
  void theManualExampleRuns() throws IOException {
    // The example of the manual chapter embeddings-openvino.xml, with the model directory of
    // this test.
    final Providers<TextEmbedderProvider> providers = Providers.of(TextEmbedderProvider.class);
    final ProviderSpec spec = ProviderSpec.of(modelDir.resolve(ONNX_MODEL),
        Map.of("vocabulary", "vocab.txt", "device", "CPU"));
    final TextEmbedderProvider provider = providers.byName("openvino")
        .orElseThrow(() -> new IllegalStateException("embeddings-openvino is not on the class path"));

    try (TextEmbedder embedder = provider.create(spec)) {
      final float[] vector = embedder.embed("OpenVINO runs the encoder in the JVM process.");
      final float[][] vectors = embedder.embedAll(List.of("first text", "second text"));
      assertEquals(embedder.dimension(), vector.length);
      assertEquals(2, vectors.length);
    }
  }

  @Test
  void aSecondInstallationIsRefused(@TempDir final Path dir) throws IOException {
    final Path library = NativeLibraryLocator.system().locate(null).orElseThrow();
    assertEquals(library.toAbsolutePath().normalize(), OpenVinoLibrary.load(library).file());
    // A link gives the same files another path, which counts as another installation.
    final Path link = Files.createSymbolicLink(dir.resolve("lib"), library.getParent());
    final Path other = link.resolve(library.getFileName());
    final IOException e = assertThrows(IOException.class, () -> OpenVinoLibrary.load(other));
    assertEquals("Cannot load the OpenVINO C library " + other + ", since this process has "
        + "loaded " + library.toAbsolutePath().normalize(), e.getMessage());
  }

  @Test
  void embedAllOfNoTextsReturnsNoVectors() throws IOException {
    try (TextEmbedder embedder = new OpenVinoTextEmbedderProvider().create(spec(ONNX_MODEL))) {
      assertArrayEquals(new float[0][], embedder.embedAll(List.of()));
    }
  }
}
