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
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.dl.vectors.OnnxTextEmbedderProvider;
import opennlp.tools.embeddings.TextEmbedderProvider;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OpenVinoTextEmbedderProviderTest {

  private static final String VOCABULARY = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n";
  private static final Path MODEL = Path.of("/models/minilm/model.onnx");

  /** A provider that finds a placeholder of the OpenVINO C library in a default location. */
  private OpenVinoTextEmbedderProvider provider;

  @BeforeEach
  void installPlaceholderLibrary(@TempDir final Path dir) throws IOException {
    final Path library = Files.writeString(
        dir.resolve(System.mapLibraryName(NativeLibraryLocator.C_LIBRARY)), "placeholder");
    provider = new OpenVinoTextEmbedderProvider(new NativeLibraryLocator(
        Map.of(NativeLibraryLocator.LIBRARY_DIR_VARIABLE, dir.toString())::get, null, "amd64",
        library.getFileName().toString()));
  }

  private static ProviderSpec spec(final Path model, final String... options) {
    final Map<String, String> map = new HashMap<>();
    for (int i = 0; i < options.length; i += 2) {
      map.put(options[i], options[i + 1]);
    }
    return ProviderSpec.of(model, map);
  }

  private static ProviderSpec spec(final String... options) {
    return spec(MODEL, options);
  }

  private static OpenVinoTextEmbedderProvider unavailable(final Path dir) {
    return new OpenVinoTextEmbedderProvider(new NativeLibraryLocator(
        Map.of(NativeLibraryLocator.LIBRARY_DIR_VARIABLE, dir.toString())::get,
        dir.resolve("missing").toString(), "amd64",
        System.mapLibraryName(NativeLibraryLocator.C_LIBRARY)));
  }

  @Test
  void nameAndPriority() {
    assertEquals("openvino", provider.name());
    assertEquals(-10, provider.priority());
    assertTrue(provider.priority() < new OnnxTextEmbedderProvider().priority());
  }

  @Test
  void theProviderIsRegistered() {
    assertTrue(Providers.of(TextEmbedderProvider.class).installed().stream()
        .anyMatch(OpenVinoTextEmbedderProvider.class::isInstance));
  }

  @ParameterizedTest
  @ValueSource(strings = {"/m/model.onnx", "/m/MODEL.ONNX", "/m/openvino_model.xml",
      "/m/model.XML"})
  void supportsOnnxAndIrFiles(final String model) {
    assertTrue(provider.supports(spec(Path.of(model), "vocabulary", "vocab.txt")));
  }

  @ParameterizedTest
  @ValueSource(strings = {"/m/model.bin", "/m/model", "/m/model.onnx.data", "/m/model.xml.bak"})
  void doesNotSupportOtherFiles(final String model) {
    assertFalse(provider.supports(spec(Path.of(model), "vocabulary", "vocab.txt")));
  }

  @Test
  void supportsEveryKnownOption() {
    assertTrue(provider.supports(spec("vocabulary", "v", "lowerCase", "true", "pooling", "cls",
        "normalize", "false", "maxLength", "128", "padding", "longest", "device", "GPU",
        "inferencePrecision", "f32", "libraryDir", "/opt/ov")));
    assertTrue(provider.supports(spec()));
  }

  @Test
  void doesNotSupportUnknownOptionsOrRemoteLocations() {
    assertFalse(provider.supports(spec("vocabulary", "v", "threads", "4")));
    assertFalse(provider.supports(
        ProviderSpec.of(URI.create("https://example.org/model.onnx"), Map.of())));
    assertFalse(provider.supports(ProviderSpec.empty()));
  }

  @Test
  void supportsRejectsNull() {
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> provider.supports(null));
    assertEquals("spec must not be null", e.getMessage());
  }

  @Test
  void settingsHaveTheDefaultsOfTheOnnxProvider() {
    final EmbedderSettings settings =
        OpenVinoTextEmbedderProvider.settings(spec("vocabulary", "vocab.txt"));
    assertEquals(new EmbedderSettings(Path.of("/models/minilm/vocab.txt"), true, Pooling.MEAN,
        true, 512, PaddingStrategy.AUTO, "CPU", null, null), settings);
  }

  @Test
  void settingsReadEveryOption() {
    final EmbedderSettings settings = OpenVinoTextEmbedderProvider.settings(spec(
        "vocabulary", "../shared/vocab.txt", "lowerCase", "false", "pooling", "cls",
        "normalize", "false", "maxLength", "128", "padding", "Max_Length", "device", "GPU.1",
        "inferencePrecision", "f32", "libraryDir", "/opt/ov/lib"));
    assertEquals(new EmbedderSettings(Path.of("/models/minilm/../shared/vocab.txt"), false,
        Pooling.CLS, false, 128, PaddingStrategy.MAX_LENGTH, "GPU.1", "f32",
        Path.of("/opt/ov/lib")), settings);
  }

  @Test
  void anAbsoluteVocabularyIsKept() {
    assertEquals(Path.of("/vocabularies/vocab.txt"), OpenVinoTextEmbedderProvider
        .settings(spec("vocabulary", "/vocabularies/vocab.txt")).vocabulary());
    assertNull(OpenVinoTextEmbedderProvider.settings(spec("vocabulary", "v")).libraryDir());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "vocabulary| |vocabulary must not be null or blank",
      "lowerCase|yes|lowerCase must be true or false",
      "lowerCase|TRUE|lowerCase must be true or false",
      "normalize|1|normalize must be true or false",
      "pooling|max|pooling must be mean or cls",
      "pooling|MEAN|pooling must be mean or cls",
      "maxLength|1|maxLength must be an integer of at least 2",
      "maxLength|-512|maxLength must be an integer of at least 2",
      "maxLength|many|maxLength must be an integer of at least 2",
      "maxLength|99999999999|maxLength must be an integer of at least 2",
      "padding|shortest|padding must be one of [auto, exact_length, longest, max_length]",
      "device| |device must not be null or blank",
      "inferencePrecision| |inferencePrecision must not be null or blank",
      "libraryDir| |libraryDir must not be null or blank"})
  void invalidOptionValuesAreRejected(final String option, final String value,
      final String message) {
    final Map<String, String> options = new HashMap<>();
    options.put("vocabulary", "vocab.txt");
    options.put(option, value == null ? " " : value);
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> OpenVinoTextEmbedderProvider.settings(ProviderSpec.of(MODEL, options)));
    assertEquals(message, e.getMessage());
  }

  @Test
  void aMissingVocabularyIsRejected() {
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> OpenVinoTextEmbedderProvider.settings(spec()));
    assertEquals("vocabulary must not be null or blank", e.getMessage());
  }

  @Test
  void createRejectsAnUnsupportedSpec() {
    final ProviderSpec spec = spec(Path.of("/m/model.bin"), "vocabulary", "v");
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> provider.create(spec));
    assertEquals("spec is not supported: " + spec, e.getMessage());
    assertThrows(IllegalArgumentException.class, () -> provider.create(null));
  }

  @Test
  void createRejectsAMissingModel(@TempDir final Path dir) {
    final Path model = dir.resolve("model.onnx");
    final IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
        () -> provider.create(spec(model, "vocabulary", "vocab.txt")));
    assertEquals("model must be a regular file: " + model, e.getMessage());
  }

  @Test
  void aSpecThatNamesTheLibraryDirIsSupportedWithoutADefaultInstallation(
      @TempDir final Path dir) {
    final OpenVinoTextEmbedderProvider notInstalled = unavailable(dir);
    assertTrue(notInstalled.isAvailable());
    assertTrue(notInstalled.supports(spec(Path.of("/m/model.xml"), "vocabulary", "vocab.txt",
        "libraryDir", "/opt/openvino/runtime/lib/intel64")));
    assertFalse(notInstalled.supports(spec(Path.of("/m/model.xml"), "vocabulary", "vocab.txt")));
  }

  @Test
  void providersSelectThisProviderForASpecThatNamesTheLibraryDir(@TempDir final Path dir) {
    final ProviderSpec spec = spec(dir.resolve("model.xml"), "vocabulary", "vocab.txt",
        "libraryDir", dir.resolve("openvino").toString());
    final Providers<TextEmbedderProvider> providers =
        Providers.of(TextEmbedderProvider.class, getClass().getClassLoader(), key -> null);
    assertInstanceOf(OpenVinoTextEmbedderProvider.class, providers.select(spec));
  }

  @Test
  void createNamesTheSearchedLocations(@TempDir final Path dir) throws IOException {
    final Path model = Files.writeString(dir.resolve("model.onnx"), "not a model");
    Files.writeString(dir.resolve("vocab.txt"), VOCABULARY);
    final String file = System.mapLibraryName(NativeLibraryLocator.C_LIBRARY);
    final IOException fromEnvironment = assertThrows(IOException.class,
        () -> unavailable(dir).create(spec(model, "vocabulary", "vocab.txt")));
    assertEquals("Cannot find the OpenVINO C library " + file + "; set the libraryDir option or "
        + "the environment variable OPENVINO_LIB_DIR, or run the OpenVINO setupvars script. "
        + "Searched: [" + dir.resolve(file) + ", " + dir.resolve("missing").resolve(file) + "]",
        fromEnvironment.getMessage());
    final Path bogus = dir.resolve("bogus");
    final IOException fromOption = assertThrows(IOException.class, () -> provider.create(
        spec(model, "vocabulary", "vocab.txt", "libraryDir", bogus.toString())));
    assertTrue(fromOption.getMessage().endsWith("Searched: [" + bogus.resolve(file) + "]"),
        fromOption.getMessage());
  }

  @Test
  void createReadsTheVocabularyBeforeTheLibrary(@TempDir final Path dir) throws IOException {
    final Path model = Files.writeString(dir.resolve("model.xml"), "<net/>");
    final IOException e = assertThrows(IOException.class,
        () -> unavailable(dir).create(spec(model, "vocabulary", "absent.txt")));
    assertEquals(NoSuchFileException.class, e.getClass());
  }

  @Test
  void aFailedOpenVinoCallNamesTheModelTheDeviceAndTheCall() {
    final FakeOpenVino fake = FakeOpenVino.bert(4);
    fake.fail("ov_core_compile_model_from_file", FakeOpenVino.GENERAL_ERROR, "no such device");
    final IOException e = assertThrows(IOException.class, () -> OpenVinoTextEmbedderProvider.open(
        fake.library(), FakeOpenVino.MODEL, FakeOpenVino.VOCABULARY,
        FakeOpenVino.settings(Pooling.MEAN, true, 512, PaddingStrategy.AUTO)));
    assertEquals("Cannot load the model model.onnx on the OpenVINO device CPU: "
        + "ov_core_compile_model_from_file failed with status -1 (GENERAL_ERROR): no such device",
        e.getMessage());
    assertInstanceOf(IllegalStateException.class, e.getCause());
    fake.verifyAndClose();
  }

  @Test
  void aModelThatIsNotASentenceEncoderIsNamed() {
    final FakeOpenVino fake = new FakeOpenVino(
        List.of(FakeOpenVino.port("attention_mask", FakeOpenVino.I64, -1, -1)),
        List.of(FakeOpenVino.port("last_hidden_state", FakeOpenVino.F32, -1, -1, 4)));
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> OpenVinoTextEmbedderProvider.open(fake.library(), FakeOpenVino.MODEL,
            FakeOpenVino.VOCABULARY,
            FakeOpenVino.settings(Pooling.MEAN, true, 512, PaddingStrategy.AUTO)));
    assertEquals("Cannot use the model model.onnx: The model has no input_ids input",
        e.getMessage());
    assertInstanceOf(InvalidFormatException.class, e.getCause());
    fake.verifyAndClose();
  }
}
