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

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.RecordComponent;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.postag.POSSample;
import opennlp.tools.util.CollectionObjectStream;
import opennlp.tools.util.ObjectStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pins the {@link BilstmPOSTrainer} contract: fail-loud validation, deterministic
 * training under one seed, and actually learning a separable pattern end to end.
 */
class BilstmPOSTrainerTest {

  private static final List<POSSample> CORPUS = List.of(
      new POSSample(new String[] {"The", "cat", "sat"}, new String[] {"D", "N", "V"}),
      new POSSample(new String[] {"A", "dog", "ran"}, new String[] {"D", "N", "V"}),
      new POSSample(new String[] {"The", "bird", "flew"}, new String[] {"D", "N", "V"}),
      new POSSample(new String[] {"A", "fish", "swam"}, new String[] {"D", "N", "V"}));

  private static final BilstmPOSTrainer.Settings TINY = new BilstmPOSTrainer.Settings(
      8, 4, 4, 8, 40, 2, 5e-3d, 5.0d, 0.1d, 1, 12, 7L, 1, 0.0d, 0, false, 1,
      0.0d, 0.0d, 1.0d, 0.0d, false);

  private static ObjectStream<POSSample> stream(List<POSSample> samples) {
    return new CollectionObjectStream<>(samples);
  }

  @Test
  void testRejectsNullArguments() {
    assertThrows(IllegalArgumentException.class, () -> BilstmPOSTrainer.train(null, TINY));
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(CORPUS), null));
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(CORPUS), TINY, (Function<CharSequence, float[]>) null));
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(CORPUS), TINY, w -> null, null));
  }

  @Test
  void testRejectsEmptyCorpus() {
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(List.of()), TINY));
  }

  @Test
  void testRejectsBrokenVectorContracts() {
    final Function<CharSequence, float[]> inconsistent = w -> {
      final String word = w.toString();
      return new float["the".equals(BilstmPOSModel.normalize(word)) ? 3 : 2];
    };
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(CORPUS), TINY, inconsistent));
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(CORPUS), TINY, w -> null));
    final List<String> withNull = new java.util.ArrayList<>();
    withNull.add("cat");
    withNull.add(null);
    assertThrows(IllegalArgumentException.class,
        () -> BilstmPOSTrainer.train(stream(CORPUS), TINY, w -> new float[2], withNull));
  }

  /**
   * Every nonsensical hyperparameter is rejected by the settings record itself, with a
   * message naming the setting. One case per row, each replacing a single setting of
   * {@link #TINY}, so a regression names the offending parameter.
   *
   * @param setting The name of the setting to replace.
   * @param value The invalid value.
   * @param message The expected exception message.
   */
  @ParameterizedTest(name = "{0} = {1}")
  @CsvSource(delimiter = '|', value = {
      "wordEmbeddingSize    | 0         | wordEmbeddingSize must be positive",
      "wordEmbeddingSize    | -1        | wordEmbeddingSize must be positive",
      "charEmbeddingSize    | 0         | charEmbeddingSize must be positive",
      "charHiddenSize       | 0         | charHiddenSize must be positive",
      "charHiddenSize       | 536870912 | charHiddenSize must not exceed 536870911",
      "hiddenSize           | 0         | hiddenSize must be positive",
      "hiddenSize           | 536870912 | hiddenSize must not exceed 536870911",
      "wordEmbeddingSize    | 2147483640 | word representation size must not exceed 2147483647",
      "epochs               | 0         | epochs must be positive",
      "batchSize            | 0         | batchSize must be positive",
      "learningRate         | 0         | learningRate must be positive",
      "learningRate         | -0.001    | learningRate must be positive",
      "learningRate         | NaN       | learningRate must be finite",
      "learningRate         | Infinity  | learningRate must be finite",
      "clipNorm             | 0         | clipNorm must be positive",
      "clipNorm             | NaN       | clipNorm must be finite",
      "dropout              | -0.1      | 'dropout must be in [0, 1)'",
      "dropout              | 1         | 'dropout must be in [0, 1)'",
      "dropout              | NaN       | 'dropout must be in [0, 1)'",
      "wordCutoff           | 0         | wordCutoff must be positive",
      "maxWordLength        | 0         | maxWordLength must be positive",
      "threads              | 0         | threads must be positive",
      "wordDropout          | 1         | 'wordDropout must be in [0, 1)'",
      "wordDropout          | NaN       | 'wordDropout must be in [0, 1)'",
      "learningRateHalfLife | -1        | learningRateHalfLife must not be negative",
      "encoderLayers        | 0         | encoderLayers must be 1 or 2",
      "encoderLayers        | 3         | encoderLayers must be 1 or 2",
      "pretrainedDropout    | -0.1      | 'pretrainedDropout must be in [0, 1)'",
      "pretrainedDropout    | 1         | 'pretrainedDropout must be in [0, 1)'",
      "encoderDropout       | -0.1      | 'encoderDropout must be in [0, 1)'",
      "encoderDropout       | 1         | 'encoderDropout must be in [0, 1)'",
      "auxLossWeight        | -0.1      | auxLossWeight must not be negative",
      "auxLossWeight        | NaN       | auxLossWeight must be finite",
      "auxLossWeight        | Infinity  | auxLossWeight must be finite",
      "pretrainedTuning     | -0.1      | pretrainedTuning must not be negative",
      "pretrainedTuning     | -Infinity | pretrainedTuning must be finite"})
  void testSettingsRejectNonsenseValues(String setting, String value, String message) {
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> settingsWith(setting, value));
    assertEquals(message, error.getMessage());
  }

  /**
   * Builds settings equal to {@link #TINY} except for one component.
   *
   * @param setting The name of the record component to replace.
   * @param value The new value, parsed according to the component type.
   * @return The settings.
   * @throws IllegalArgumentException If the record constructor rejects the value.
   * @throws ReflectiveOperationException If the record cannot be built reflectively.
   */
  private static BilstmPOSTrainer.Settings settingsWith(String setting, String value)
      throws ReflectiveOperationException {
    final RecordComponent[] components = BilstmPOSTrainer.Settings.class.getRecordComponents();
    final Class<?>[] types = new Class<?>[components.length];
    final Object[] values = new Object[components.length];
    boolean replaced = false;
    for (int i = 0; i < components.length; i++) {
      types[i] = components[i].getType();
      if (components[i].getName().equals(setting)) {
        values[i] = types[i] == int.class ? (Object) Integer.parseInt(value)
            : (Object) Double.parseDouble(value);
        replaced = true;
      } else {
        values[i] = components[i].getAccessor().invoke(TINY);
      }
    }
    assertTrue(replaced, "no setting named " + setting);
    try {
      return BilstmPOSTrainer.Settings.class.getDeclaredConstructor(types).newInstance(values);
    } catch (InvocationTargetException e) {
      if (e.getCause() instanceof IllegalArgumentException cause) {
        throw cause;
      }
      throw e;
    }
  }

  /**
   * Pins the default hyperparameters the user manual lists, both through
   * {@link BilstmPOSTrainer.Settings#defaults()} and the named constants. The worker
   * count is the number of available processors.
   */
  @Test
  void testDefaultSettings() {
    assertEquals(new BilstmPOSTrainer.Settings(100, 25, 50, 128, 20, 16, 1e-3d, 5.0d, 0.33d,
        2, 40, 17L, Runtime.getRuntime().availableProcessors(), 0.0d, 0, false, 1, 0.0d,
        0.0d, 1.0d, 0.0d, false), BilstmPOSTrainer.Settings.defaults());
    assertEquals(100, BilstmPOSTrainer.Settings.DEFAULT_WORD_EMBEDDING_SIZE);
    assertEquals(25, BilstmPOSTrainer.Settings.DEFAULT_CHAR_EMBEDDING_SIZE);
    assertEquals(50, BilstmPOSTrainer.Settings.DEFAULT_CHAR_HIDDEN_SIZE);
    assertEquals(128, BilstmPOSTrainer.Settings.DEFAULT_HIDDEN_SIZE);
    assertEquals(20, BilstmPOSTrainer.Settings.DEFAULT_EPOCHS);
    assertEquals(16, BilstmPOSTrainer.Settings.DEFAULT_BATCH_SIZE);
    assertEquals(1e-3d, BilstmPOSTrainer.Settings.DEFAULT_LEARNING_RATE);
    assertEquals(5.0d, BilstmPOSTrainer.Settings.DEFAULT_CLIP_NORM);
    assertEquals(0.33d, BilstmPOSTrainer.Settings.DEFAULT_DROPOUT);
    assertEquals(2, BilstmPOSTrainer.Settings.DEFAULT_WORD_CUTOFF);
    assertEquals(40, BilstmPOSTrainer.Settings.DEFAULT_MAX_WORD_LENGTH);
    assertEquals(17L, BilstmPOSTrainer.Settings.DEFAULT_SEED);
    assertEquals(0.0d, BilstmPOSTrainer.Settings.DEFAULT_WORD_DROPOUT);
    assertEquals(0, BilstmPOSTrainer.Settings.DEFAULT_LEARNING_RATE_HALF_LIFE);
    assertFalse(BilstmPOSTrainer.Settings.DEFAULT_CRF);
    assertEquals(1, BilstmPOSTrainer.Settings.DEFAULT_ENCODER_LAYERS);
    assertEquals(0.0d, BilstmPOSTrainer.Settings.DEFAULT_PRETRAINED_DROPOUT);
    assertEquals(0.0d, BilstmPOSTrainer.Settings.DEFAULT_ENCODER_DROPOUT);
    assertEquals(1.0d, BilstmPOSTrainer.Settings.DEFAULT_AUX_LOSS_WEIGHT);
    assertEquals(0.0d, BilstmPOSTrainer.Settings.DEFAULT_PRETRAINED_TUNING);
    assertFalse(BilstmPOSTrainer.Settings.DEFAULT_PRETRAINED_ADAPTER);
  }

  @Test
  void testRejectsAdapterCombinedWithTuning() {
    // the adapter and the fine-tuning path are two different owners of the
    // pretrained block's gradients; combining them is unsupported
    final IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
        () -> new BilstmPOSTrainer.Settings(8, 4, 4, 8, 40, 2, 5e-3d, 5.0d, 0.1d, 1, 12,
            7L, 1, 0.0d, 0, false, 1, 0.0d, 0.0d, 1.0d, 0.5d, true));
    assertEquals("pretrainedAdapter and pretrainedTuning must not be combined",
        error.getMessage());
  }

  @Test
  void testLearnsSeparablePattern() throws IOException {
    final BilstmPOSModel model = BilstmPOSTrainer.train(stream(CORPUS), TINY);
    final BilstmPOSTagger tagger = new BilstmPOSTagger(model);
    for (final POSSample sample : CORPUS) {
      assertArrayEquals(sample.getTags(), tagger.tag(sample.getSentence()));
    }
  }

  @Test
  void testLearnsSeparablePatternMultiTask() throws IOException {
    // the auxiliary taggings regularize training but never change the model's shape:
    // the trained tagger still answers UPOS only
    final List<BilstmPOSTrainer.MultiTaskSample> corpus = new java.util.ArrayList<>();
    for (final POSSample sample : CORPUS) {
      final String[] xpos = new String[sample.getTags().length];
      final String[] feats = new String[sample.getTags().length];
      for (int i = 0; i < xpos.length; i++) {
        xpos[i] = sample.getTags()[i] + "X";
        feats[i] = i == 0 ? "_" : "Number=Sing";
      }
      corpus.add(new BilstmPOSTrainer.MultiTaskSample(sample.getSentence(),
          sample.getTags(), xpos, feats));
    }
    final BilstmPOSModel model = BilstmPOSTrainer.trainMultiTask(
        new CollectionObjectStream<>(corpus), TINY, null, null);
    final BilstmPOSTagger tagger = new BilstmPOSTagger(model);
    for (final POSSample sample : CORPUS) {
      assertArrayEquals(sample.getTags(), tagger.tag(sample.getSentence()));
    }
  }

  @Test
  void testMultiTaskSampleRejectsMisalignedTaggings() {
    assertThrows(IllegalArgumentException.class,
        () -> new BilstmPOSTrainer.MultiTaskSample(new String[] {"a", "b"},
            new String[] {"D"}, null, null));
    assertThrows(IllegalArgumentException.class,
        () -> new BilstmPOSTrainer.MultiTaskSample(new String[] {"a"},
            new String[] {"D"}, new String[] {"DT", "NN"}, null));
  }

  @Test
  void testLearnsSeparablePatternWithCrf() throws IOException {
    final BilstmPOSModel model = BilstmPOSTrainer.train(stream(CORPUS),
        new BilstmPOSTrainer.Settings(8, 4, 4, 8, 40, 2, 5e-3d, 5.0d, 0.1d, 1, 12, 7L,
            1, 0.0d, 0, true, 1, 0.0d, 0.0d, 1.0d, 0.0d, false));
    final BilstmPOSTagger tagger = new BilstmPOSTagger(model);
    for (final POSSample sample : CORPUS) {
      assertArrayEquals(sample.getTags(), tagger.tag(sample.getSentence()));
    }
  }

  @Test
  void testPretrainedTuningChangesStoredTable() throws IOException {
    final java.util.function.Function<CharSequence, float[]> vectors =
        w -> new float[] {1.0f, 0.0f};
    final BilstmPOSModel frozen = BilstmPOSTrainer.train(stream(CORPUS), TINY, vectors);
    final BilstmPOSModel tuned = BilstmPOSTrainer.train(stream(CORPUS),
        new BilstmPOSTrainer.Settings(8, 4, 4, 8, 40, 2, 5e-3d, 5.0d, 0.1d, 1, 12, 7L,
            1, 0.0d, 0, false, 1, 0.0d, 0.0d, 1.0d, 0.5d, false),
        vectors);
    final float[] frozenRow = frozen.pretrainedVector("cat");
    final float[] tunedRow = tuned.pretrainedVector("cat");
    boolean changed = false;
    for (int i = 0; i < frozenRow.length; i++) {
      if (frozenRow[i] != tunedRow[i]) {
        changed = true;
      }
    }
    assertTrue(changed, "fine-tuning must change the stored vector table");
  }

  /**
   * The same samples, settings and seed train a byte-identical model, with one worker
   * and with several, and with every optional block switched on; another seed trains
   * a different model.
   *
   * @param threads The worker count.
   * @param optional Whether to switch on CRF, the second encoder layer, dropout on
   *                 every path and fine-tuned word vectors.
   * @throws IOException If training or serialization fails.
   */
  @ParameterizedTest(name = "threads={0}, optional={1}")
  @CsvSource({"1, false", "3, false", "1, true", "3, true"})
  void testSameSeedTrainsTheSameModelBytes(int threads, boolean optional)
      throws IOException {
    final byte[] first = modelBytes(threads, optional, 7L);
    assertArrayEquals(first, modelBytes(threads, optional, 7L));
    assertFalse(Arrays.equals(first, modelBytes(threads, optional, 8L)),
        "another seed must initialize and shuffle differently");
  }

  /**
   * Trains on {@link #CORPUS} and saves the model.
   *
   * @param threads The worker count.
   * @param optional Whether to switch on every optional block.
   * @param seed The seed.
   * @return The saved model.
   * @throws IOException If training or serialization fails.
   */
  private static byte[] modelBytes(int threads, boolean optional, long seed)
      throws IOException {
    final BilstmPOSTrainer.Settings settings = new BilstmPOSTrainer.Settings(8, 4, 4, 8, 5,
        2, 5e-3d, 5.0d, 0.1d, 1, 12, seed, threads, optional ? 0.1d : 0.0d, 0, optional,
        optional ? 2 : 1, optional ? 0.1d : 0.0d, optional ? 0.1d : 0.0d, 1.0d,
        optional ? 0.5d : 0.0d, false);
    final BilstmPOSModel model = optional
        ? BilstmPOSTrainer.train(stream(CORPUS), settings,
            word -> new float[] {word.length(), word.charAt(0)})
        : BilstmPOSTrainer.train(stream(CORPUS), settings);
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    model.serialize(bytes);
    return bytes.toByteArray();
  }

  @Test
  void testParallelTrainingMatchesSequential() throws IOException {
    // Worker counts change the grouping of partial sums and can change rounding.
    final BilstmPOSModel sequential = BilstmPOSTrainer.train(stream(CORPUS), TINY);
    final BilstmPOSModel parallel = BilstmPOSTrainer.train(stream(CORPUS),
        new BilstmPOSTrainer.Settings(8, 4, 4, 8, 40, 2, 5e-3d, 5.0d, 0.1d, 1, 12, 7L,
            3, 0.0d, 0, false, 1, 0.0d, 0.0d, 1.0d, 0.0d, false));
    final String[] sentence = {"The", "cat", "ran"};
    final double[][] expected = sequential.score(sentence);
    final double[][] actual = parallel.score(sentence);
    for (int t = 0; t < sentence.length; t++) {
      assertArrayEquals(expected[t], actual[t], 1e-6d);
    }
  }

  @Test
  void testTrainsWithPretrainedTable() throws IOException {
    final Function<CharSequence, float[]> vectors =
        w -> new float[] {w.length(), w.charAt(0)};
    final BilstmPOSModel model =
        BilstmPOSTrainer.train(stream(CORPUS), TINY, vectors, List.of("unseen"));
    // a lexicon-only word resolves through the table at tagging time
    final String[] tags = new BilstmPOSTagger(model).tag(new String[] {"unseen"});
    assertEquals(1, tags.length);
  }
}
