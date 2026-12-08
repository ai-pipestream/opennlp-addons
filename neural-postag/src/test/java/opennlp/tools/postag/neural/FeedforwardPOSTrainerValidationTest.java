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

package opennlp.tools.postag.neural;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.stream.Stream;

import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.postag.POSSample;
import opennlp.tools.util.ObjectStreamUtils;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Checks numerical inputs and failure reporting during feedforward POS training. */
class FeedforwardPOSTrainerValidationTest {

  private static final String CAT = "cat";
  private static final String DOG = "dog";
  private static final String OWL = "owl";
  private static final List<POSSample> SAMPLES = List.of(
      new POSSample(new String[] {"Cat", "DOG"}, new String[] {"NN", "VB"}));

  @TempDir
  Path temporary;

  /** {@return non-finite values for each floating-point setting} */
  private static Stream<Arguments> nonFiniteSettings() {
    return Stream.of("learningRate", "l2", "dropout").flatMap(field ->
        Stream.of(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)
            .map(value -> Arguments.of(field, value)));
  }

  /**
   * Floating-point settings must reject NaN and infinities.
   *
   * @param field The setting name.
   * @param value The invalid value.
   */
  @ParameterizedTest
  @MethodSource("nonFiniteSettings")
  void testNonFiniteSetting(String field, double value) {
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> new FeedforwardPOSTrainer.Settings(2, 4, 1, 2,
            field.equals("learningRate") ? value : 0.05,
            field.equals("l2") ? value : 0,
            field.equals("dropout") ? value : 0, 1, 1, 17));
    assertEquals(field.equals("dropout") ? "dropout must be in [0, 1)"
        : field + " must be finite", error.getMessage());
  }

  /** {@return non-finite vector components in training and additional words} */
  private static Stream<Arguments> nonFiniteVectors() {
    return Stream.of(CAT, DOG, OWL).flatMap(word ->
        Stream.of(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)
            .flatMap(value -> Stream.of(0, 1, 2)
                .map(index -> Arguments.of(word, value, index))));
  }

  /**
   * Both vector overloads reject invalid components before optimization.
   *
   * @param word The word with an invalid vector.
   * @param value The invalid component.
   * @param index The component index.
   */
  @ParameterizedTest
  @MethodSource("nonFiniteVectors")
  void testNonFiniteVector(String word, float value, int index) {
    final float[] invalid = {0.1f, 0.2f, 0.3f};
    invalid[index] = value;
    final Function<CharSequence, float[]> vectors = token -> token.toString().equals(word)
        ? invalid : new float[] {0.1f, 0.2f, 0.3f};
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class, () -> {
      if (word.equals(CAT)) {
        FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(SAMPLES),
            settings(0.05, 0), vectors);
      } else {
        FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(SAMPLES),
            settings(0.05, 0), vectors, List.of("OWL"));
      }
    });
    assertEquals("wordVectors returned a non-finite value at index " + index + " for: " + word,
        error.getMessage());
    assertEquals(Float.floatToIntBits(value), Float.floatToIntBits(invalid[index]));
  }

  /** {@return finite settings that overflow the optimizer's arithmetic} */
  private static Stream<Arguments> divergentSettings() {
    return Stream.of(
        Arguments.of(Double.MAX_VALUE, 0.0),
        Arguments.of((double) Float.MAX_VALUE * 16, 0.0),
        Arguments.of(0.05, Double.MAX_VALUE));
  }

  /**
   * Arithmetic overflow must be reported by training.
   *
   * @param learningRate The finite step size.
   * @param l2 The finite regularization value.
   */
  @ParameterizedTest
  @MethodSource("divergentSettings")
  void testTrainingDivergence(double learningRate, double l2) {
    final IllegalStateException error = assertThrows(IllegalStateException.class,
        () -> FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(SAMPLES),
            settings(learningRate, l2)));
    assertEquals("training produced non-finite values; check learningRate, l2 and word vectors",
        error.getMessage());
  }

  /**
   * Small positive learning rates remain valid and produce loadable models.
   *
   * @param learningRate The finite positive step size.
   * @throws IOException If training or model loading fails.
   */
  @ParameterizedTest
  @ValueSource(doubles = {Double.MIN_VALUE, Double.MIN_NORMAL, 0.05})
  void testFiniteSettings(double learningRate) throws IOException {
    final FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
        ObjectStreamUtils.createObjectStream(SAMPLES), settings(learningRate, 0));
    assertLoadable(model);
  }

  /**
   * Finite regularization is accepted when the arithmetic remains finite.
   *
   * @param l2 The non-negative regularization value.
   * @throws IOException If training or model loading fails.
   */
  @ParameterizedTest
  @ValueSource(doubles = {0.0, -0.0, Double.MIN_NORMAL, 1e100})
  void testFiniteRegularization(double l2) throws IOException {
    final FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
        ObjectStreamUtils.createObjectStream(SAMPLES), settings(0.05, l2));
    assertLoadable(model);
  }

  /**
   * Finite vector components are accepted without clipping or source-array modification.
   *
   * @param value The vector component to preserve.
   * @throws IOException If training or model loading fails.
   */
  @ParameterizedTest
  @ValueSource(floats = {0.0f, -0.0f, Float.MIN_VALUE, Float.MIN_NORMAL,
      Float.MAX_VALUE, -Float.MAX_VALUE})
  void testFiniteVectors(float value) throws IOException {
    final float[] source = {value, 0.25f};
    final FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
        ObjectStreamUtils.createObjectStream(SAMPLES), settings(0.05, 0),
        word -> source, List.of("OWL"));
    assertArrayEquals(new float[] {value, 0.25f}, source);
    final int row = model.pretrainedRows(new String[] {OWL}, 0)[2];
    assertArrayEquals(source, model.pretrainedVectors()[row]);
    Arrays.fill(source, 99.0f);
    assertArrayEquals(new float[] {value, 0.25f}, model.pretrainedVectors()[row]);
    assertLoadable(model);
  }

  /**
   * {@return words at and just past the longest symbol the model format stores, in
   * one-, two-, three- and six-byte modified UTF-8 characters}
   */
  private static Stream<Arguments> longWords() {
    return Stream.of(
        Arguments.of("a".repeat(65535), true, "65535 one-byte characters"),
        Arguments.of("a".repeat(65536), false, "65536 one-byte characters"),
        Arguments.of("\u00e9".repeat(32767), true, "32767 two-byte characters"),
        Arguments.of("\u00e9".repeat(32768), false, "32768 two-byte characters"),
        Arguments.of("\u0800".repeat(21845), true, "21845 three-byte characters"),
        Arguments.of("\u0800".repeat(21846), false, "21846 three-byte characters"),
        Arguments.of("\uD83D\uDC15".repeat(10922), true, "10922 supplementary characters"),
        Arguments.of("\uD83D\uDC15".repeat(10923), false, "10923 supplementary characters"));
  }

  /**
   * A training word too long for the model format is left out of the word and vector
   * vocabularies, so it tags as an unknown word and the trained model can still be
   * saved and loaded. A word that fits keeps its own embedding and vector.
   *
   * @param word The long training word.
   * @param stored Whether the word fits the model format.
   * @param description The word, described for the test name.
   * @throws IOException If training, saving or loading fails.
   */
  @ParameterizedTest(name = "{2}")
  @MethodSource("longWords")
  void testLongTrainingWordKeepsTheModelStorable(String word, boolean stored,
      String description) throws IOException {
    final List<POSSample> samples = List.of(
        new POSSample(new String[] {"the", word}, new String[] {"DT", "NN"}),
        new POSSample(new String[] {"the", DOG}, new String[] {"DT", "NN"}));
    final FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
        ObjectStreamUtils.createObjectStream(samples), settings(0.05, 0),
        token -> new float[] {1f, 0f});
    final String[] sentence = {"the", word};
    assertArrayEquals(new FeedforwardPOSTagger(model).tag(sentence),
        new FeedforwardPOSTagger(assertLoadable(model)).tag(sentence));
    assertEquals(stored, model.wordIds().containsKey(word));
    assertEquals(stored,
        model.pretrainedRows(sentence, 1)[2] != FeedforwardPOSModel.NO_VECTOR);
  }

  /**
   * A lexicon word too long for the model format is skipped like a word without a
   * vector, so the trained model can still be saved and loaded.
   *
   * @param word The long lexicon word.
   * @param stored Whether the word fits the model format.
   * @param description The word, described for the test name.
   * @throws IOException If training, saving or loading fails.
   */
  @ParameterizedTest(name = "{2}")
  @MethodSource("longWords")
  void testLongLexiconWordKeepsTheModelStorable(String word, boolean stored,
      String description) throws IOException {
    final FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
        ObjectStreamUtils.createObjectStream(SAMPLES), settings(0.05, 0),
        token -> new float[] {1f, 0f}, List.of(word));
    final String[] sentence = {word};
    assertArrayEquals(new FeedforwardPOSTagger(model).tag(sentence),
        new FeedforwardPOSTagger(assertLoadable(model)).tag(sentence));
    assertEquals(stored,
        model.pretrainedRows(sentence, 0)[2] != FeedforwardPOSModel.NO_VECTOR);
  }

  /**
   * Settings whose model would hold a matrix larger than the model format stores are
   * rejected before any weight is allocated, so training never produces a model that
   * cannot be loaded. The run happens in a child JVM with a small heap, where
   * allocating such a matrix would fail at once.
   *
   * @param embeddingSize The embedding dimensionality.
   * @param hiddenSize The hidden layer width.
   * @param message The expected exception message.
   * @throws Exception If the child JVM cannot run.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "67108864 | 1 | the embedding matrix would hold 1476395008 values, "
          + "more than the 1073741824 the model format stores",
      "16777216 | 8 | the hidden weight matrix would hold 1610612736 values, "
          + "more than the 1073741824 the model format stores"})
  void testModelTooLargeForTheFormat(int embeddingSize, int hiddenSize, String message)
      throws Exception {
    final Path log = temporary.resolve("trainer.log");
    final Process process = new ProcessBuilder(
        Path.of(System.getProperty("java.home"), "bin", "java").toString(),
        "-Xmx64m", "-cp", System.getProperty("surefire.test.class.path",
            System.getProperty("java.class.path")), TrainProbe.class.getName(),
        Integer.toString(embeddingSize), Integer.toString(hiddenSize))
        .redirectErrorStream(true).redirectOutput(log.toFile()).start();
    try {
      assertTrue(process.waitFor(20, TimeUnit.SECONDS), "trainer did not finish");
      assertEquals(0, process.exitValue(), Files.readString(log));
      assertTrue(Files.readAllLines(log).contains(message), Files.readString(log));
    } finally {
      process.destroyForcibly();
      assertTrue(process.waitFor(5, TimeUnit.SECONDS), "trainer process did not exit");
    }
  }

  /** Trains on the shared samples in a child JVM with the given layer sizes. */
  public static class TrainProbe {

    /**
     * Exits normally only when training rejects the settings with an
     * {@link IllegalArgumentException}, whose message it prints.
     *
     * @param arguments The embedding size and the hidden size.
     * @throws IOException If reading the in-memory samples fails.
     */
    public static void main(String[] arguments) throws IOException {
      try {
        FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(SAMPLES),
            new FeedforwardPOSTrainer.Settings(Integer.parseInt(arguments[0]),
                Integer.parseInt(arguments[1]), 1, 1, 0.05, 0, 0, 1, 1, 17));
        throw new AssertionError("the settings were accepted");
      } catch (IllegalArgumentException expected) {
        System.out.println(expected.getMessage());
      }
    }
  }

  /**
   * Confirms that a trained model satisfies the serialized model contract.
   *
   * @param model The trained model.
   * @return The model after a serialization round trip.
   * @throws IOException If serialization or loading fails.
   */
  private FeedforwardPOSModel assertLoadable(FeedforwardPOSModel model) throws IOException {
    final ByteArrayOutputStream output = new ByteArrayOutputStream();
    model.serialize(output);
    final FeedforwardPOSModel reloaded = FeedforwardPOSModel.load(
        new ByteArrayInputStream(output.toByteArray()));
    assertArrayEquals(model.tags(), reloaded.tags());
    return reloaded;
  }

  /**
   * Creates small, deterministic training settings without dropout.
   *
   * @param learningRate The step size.
   * @param l2 The regularization value.
   * @return The settings.
   */
  private FeedforwardPOSTrainer.Settings settings(double learningRate, double l2) {
    return new FeedforwardPOSTrainer.Settings(2, 4, 1, 2, learningRate, l2, 0, 1, 1, 17);
  }
}
