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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.postag.POSSample;
import opennlp.tools.util.ObjectStreamUtils;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/** Pins the default settings and the reproducibility of feedforward POS training. */
class FeedforwardPOSTrainerTest {

  /**
   * Builds a small corpus with repeated and single words, so the run exercises the
   * cutoffs, the unknown embeddings and the shuffled minibatches.
   *
   * @return The training samples. Never {@code null}.
   */
  private static List<POSSample> corpus() {
    final List<POSSample> distinct = List.of(
        new POSSample(new String[] {"The", "dog", "barks", "."},
            new String[] {"DT", "NN", "VBZ", "."}),
        new POSSample(new String[] {"Dogs", "bark", "at", "2", "cats"},
            new String[] {"NNS", "VBP", "IN", "CD", "NNS"}));
    final List<POSSample> corpus = new ArrayList<>();
    for (int i = 0; i < 6; i++) {
      corpus.addAll(distinct);
    }
    corpus.add(new POSSample(new String[] {"Owls", "hoot"}, new String[] {"NNS", "VBP"}));
    return corpus;
  }

  /**
   * Trains a model with dropout and serializes it.
   *
   * @param seed The random seed.
   * @param vectors Whether to train with pretrained word vectors.
   * @return The serialized model.
   * @throws IOException If training or serialization fails.
   */
  private static byte[] train(long seed, boolean vectors) throws IOException {
    final FeedforwardPOSTrainer.Settings settings = new FeedforwardPOSTrainer.Settings(
        8, 16, 3, 4, 0.05, 1e-8, 0.5, 2, 2, seed);
    final FeedforwardPOSModel model = vectors
        ? FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(corpus()), settings,
            word -> new float[] {word.length(), word.charAt(0)})
        : FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(corpus()), settings);
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    model.serialize(out);
    return out.toByteArray();
  }

  /**
   * Two runs with the same samples, settings and seed produce byte-identical models,
   * with and without word vectors and with dropout drawing from the seeded generator;
   * another seed produces another model.
   *
   * @param vectors Whether to train with pretrained word vectors.
   * @throws IOException If training or serialization fails.
   */
  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testSameSeedTrainsTheSameModelBytes(boolean vectors) throws IOException {
    final byte[] first = train(17L, vectors);
    assertArrayEquals(first, train(17L, vectors));
    assertFalse(Arrays.equals(first, train(18L, vectors)),
        "another seed must initialize and shuffle differently");
  }

  /**
   * Pins the default hyperparameters the user manual lists, both through
   * {@link FeedforwardPOSTrainer.Settings#defaults()} and the named constants.
   */
  @Test
  void testDefaultSettings() {
    assertEquals(new FeedforwardPOSTrainer.Settings(50, 200, 10, 256, 0.02, 1e-8, 0.5, 2, 2, 17L),
        FeedforwardPOSTrainer.Settings.defaults());
    assertEquals(50, FeedforwardPOSTrainer.Settings.DEFAULT_EMBEDDING_SIZE);
    assertEquals(200, FeedforwardPOSTrainer.Settings.DEFAULT_HIDDEN_SIZE);
    assertEquals(10, FeedforwardPOSTrainer.Settings.DEFAULT_EPOCHS);
    assertEquals(256, FeedforwardPOSTrainer.Settings.DEFAULT_BATCH_SIZE);
    assertEquals(0.02, FeedforwardPOSTrainer.Settings.DEFAULT_LEARNING_RATE);
    assertEquals(1e-8, FeedforwardPOSTrainer.Settings.DEFAULT_L2);
    assertEquals(0.5, FeedforwardPOSTrainer.Settings.DEFAULT_DROPOUT);
    assertEquals(2, FeedforwardPOSTrainer.Settings.DEFAULT_WORD_CUTOFF);
    assertEquals(2, FeedforwardPOSTrainer.Settings.DEFAULT_SUFFIX_CUTOFF);
    assertEquals(17L, FeedforwardPOSTrainer.Settings.DEFAULT_SEED);
  }
}
