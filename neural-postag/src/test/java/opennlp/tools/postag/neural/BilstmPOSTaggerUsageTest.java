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

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.postag.POSSample;
import opennlp.tools.postag.neural.BilstmPOSTrainer.MultiTaskSample;
import opennlp.tools.postag.neural.BilstmPOSTrainer.Settings;
import opennlp.tools.util.ObjectStream;
import opennlp.tools.util.ObjectStreamUtils;
import opennlp.tools.util.Sequence;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the code listings of the BiLSTM tagger section of the user manual, one test per
 * listing: train and tag, switch on the CRF output layer and the second encoder layer,
 * read the tag probabilities, train with pretrained word vectors, train multi-task,
 * and save and load a model. The corpus lives inside the test, the seed is fixed and
 * training runs on one worker, so the asserted tags are the exact output of a
 * reproducible training run.
 */
public class BilstmPOSTaggerUsageTest {

  @TempDir
  Path temporary;

  /**
   * Small settings without dropout on one worker, so the tiny training run converges
   * and is reproducible.
   *
   * @return The settings of the manual's first listing.
   */
  private static Settings settings() {
    // wordEmbeddingSize, charEmbeddingSize, charHiddenSize,
    // hiddenSize, epochs, batchSize, learningRate, clipNorm,
    // dropout, wordCutoff, maxWordLength, seed, threads,
    // wordDropout, learningRateHalfLife, crf, encoderLayers,
    // pretrainedDropout, encoderDropout, auxLossWeight,
    // pretrainedTuning, pretrainedAdapter
    final Settings settings = new Settings(16, 8, 8, 16, 60, 8, 0.05,
        5.0, 0.0, 1, 16, 17L, 1, 0.0, 0, false, 1, 0.0, 0.0, 1.0,
        0.0, false);
    return settings;
  }

  /**
   * Builds the tiny in-memory training corpus. Each distinct sentence is repeated so
   * that the network sees every word often enough to learn stable tag decisions, and
   * every word clears the frequency cutoff for its own embedding.
   *
   * @return The training samples. Never {@code null} and never empty.
   */
  private static List<POSSample> corpus() {
    final List<POSSample> distinct = List.of(
        new POSSample(new String[] {"the", "dog", "barks"},
            new String[] {"DT", "NN", "VBZ"}),
        new POSSample(new String[] {"the", "cat", "sleeps"},
            new String[] {"DT", "NN", "VBZ"}),
        new POSSample(new String[] {"a", "bird", "sings"},
            new String[] {"DT", "NN", "VBZ"}),
        new POSSample(new String[] {"dogs", "bark"},
            new String[] {"NNS", "VBP"}),
        new POSSample(new String[] {"cats", "sleep"},
            new String[] {"NNS", "VBP"}));
    final List<POSSample> corpus = new ArrayList<>();
    for (int i = 0; i < 40; i++) {
      corpus.addAll(distinct);
    }
    return corpus;
  }

  /**
   * Trains a model on the in-test corpus with the settings of the first listing.
   *
   * @param crf Whether to switch on the CRF output layer.
   * @return The trained model.
   * @throws IOException If reading the in-memory samples fails.
   */
  private static BilstmPOSModel trainedModel(boolean crf) throws IOException {
    final Settings base = settings();
    final Settings settings = new Settings(base.wordEmbeddingSize(),
        base.charEmbeddingSize(), base.charHiddenSize(), base.hiddenSize(), base.epochs(),
        base.batchSize(), base.learningRate(), base.clipNorm(), base.dropout(),
        base.wordCutoff(), base.maxWordLength(), base.seed(), base.threads(),
        base.wordDropout(), base.learningRateHalfLife(), crf, base.encoderLayers(),
        base.pretrainedDropout(), base.encoderDropout(), base.auxLossWeight(),
        base.pretrainedTuning(), base.pretrainedAdapter());
    return BilstmPOSTrainer.train(ObjectStreamUtils.createObjectStream(corpus()), settings);
  }

  /**
   * Runs the manual's first listing: train on samples, wrap the model in a tagger and
   * tag. The first sentence recombines words from different training sentences and
   * the second is a training sentence, so together they show that the tagger
   * generalizes over its vocabulary rather than replaying stored sentences.
   *
   * @throws IOException If reading the in-memory samples fails.
   */
  @Test
  void testTrainThenTag() throws IOException {
    final ObjectStream<POSSample> sampleStream =
        ObjectStreamUtils.createObjectStream(corpus());
    final Settings settings = settings();

    final BilstmPOSModel model =
        BilstmPOSTrainer.train(sampleStream, settings);
    final BilstmPOSTagger tagger = new BilstmPOSTagger(model);

    final String[] tags = tagger.tag(new String[] {"the", "cat", "barks"});

    // "cat" only occurred before "sleeps" and "barks" only after "dog" in training.
    assertArrayEquals(new String[] {"DT", "NN", "VBZ"}, tags);
    assertArrayEquals(new String[] {"NNS", "VBP"},
        tagger.tag(new String[] {"dogs", "bark"}));
  }

  /**
   * Runs the manual's listing that switches on CRF decoding and the second encoder
   * layer on the same corpus; the tagger still tags both sentences right.
   *
   * @throws IOException If reading the in-memory samples fails.
   */
  @Test
  void testTrainThenTagWithCrfAndSecondEncoderLayer() throws IOException {
    final ObjectStream<POSSample> sampleStream =
        ObjectStreamUtils.createObjectStream(corpus());

    // The settings above with crf = true and encoderLayers = 2.
    final Settings accurate = new Settings(16, 8, 8, 16, 60, 8, 0.05,
        5.0, 0.0, 1, 16, 17L, 1, 0.0, 0, true, 2, 0.0, 0.0, 1.0,
        0.0, false);

    final BilstmPOSTagger tagger = new BilstmPOSTagger(
        BilstmPOSTrainer.train(sampleStream, accurate));
    final String[] tags = tagger.tag(new String[] {"the", "cat", "barks"});

    assertArrayEquals(new String[] {"DT", "NN", "VBZ"}, tags);
    assertArrayEquals(new String[] {"NNS", "VBP"},
        tagger.tag(new String[] {"dogs", "bark"}));
  }

  /**
   * Runs the manual's probability listing on a CRF model: {@code topKSequences} returns
   * the Viterbi tagging as one {@link Sequence} with the posterior probability of each
   * assigned tag, each in {@code (0, 1]}, and a score that is the sum of their logs.
   *
   * @throws IOException If reading the in-memory samples fails.
   */
  @Test
  void testReadTaggingConfidences() throws IOException {
    final BilstmPOSTagger tagger = new BilstmPOSTagger(trainedModel(true));

    final String[] sentence = {"the", "cat", "barks"};
    final Sequence[] sequences = tagger.topKSequences(sentence);
    final Sequence best = sequences[0];

    // One probability per token, each in (0, 1]:
    final double[] probs = best.getProbs();

    assertEquals(1, sequences.length, "the decoder returns exactly one sequence");
    assertEquals(List.of("DT", "NN", "VBZ"), best.getOutcomes());
    assertEquals(List.of(tagger.tag(sentence)), best.getOutcomes());
    assertEquals(3, probs.length);
    double logSum = 0.0d;
    for (final double prob : probs) {
      assertTrue(prob > 0.0d && prob <= 1.0d,
          "a tag probability must lie in (0, 1] but was " + prob);
      logSum += StrictMath.log(prob);
    }
    assertEquals(logSum, best.getScore(), 1e-12d,
        "the sequence score must be the sum of the log probabilities");
  }

  /**
   * Runs the manual's word vector listing: the source maps lowercased words to vectors,
   * the model stores the vectors of the training words and of the lexicon word
   * {@code puppies}, which never occurs in training, and tags without the source.
   *
   * @throws IOException If reading the in-memory samples fails.
   */
  @Test
  void testTrainWithWordVectors() throws IOException {
    final float[] plural = {1f, 0f};
    final float[] singular = {0f, 1f};
    final Map<String, float[]> vectors = Map.of("dog", singular, "cat", singular,
        "bird", singular, "dogs", plural, "cats", plural, "puppies", plural);
    final ObjectStream<POSSample> sampleStream =
        ObjectStreamUtils.createObjectStream(corpus());
    final Settings settings = settings();

    // A vector per known word, null for a word without one.
    final Function<CharSequence, float[]> wordVectors =
        word -> vectors.get(word.toString());

    final BilstmPOSModel model = BilstmPOSTrainer.train(
        sampleStream, settings, wordVectors, List.of("puppies"));

    final BilstmPOSTagger tagger = new BilstmPOSTagger(model);
    final String[] tags = tagger.tag(new String[] {"puppies", "bark"});

    assertArrayEquals(plural, model.pretrainedVector("puppies"));
    assertArrayEquals(new String[] {"NNS", "VBP"}, tags);
  }

  /**
   * Runs the manual's multi-task listing: samples carry the universal tags the model
   * learns to predict and the treebank tags and features of auxiliary heads, which
   * shape the shared encoder during training and are dropped afterwards.
   *
   * @throws IOException If reading the in-memory samples fails.
   */
  @Test
  void testTrainMultiTask() throws IOException {
    final ObjectStream<MultiTaskSample> multiTaskStream =
        ObjectStreamUtils.createObjectStream(multiTaskCorpus());
    final Settings settings = settings();

    // Tokens, universal tags, and the optional treebank tags
    // and features; null marks a column a sentence does not have.
    final MultiTaskSample sample = new MultiTaskSample(
        new String[] {"the", "dog", "barks"},
        new String[] {"DET", "NOUN", "VERB"},
        new String[] {"DT", "NN", "VBZ"},
        null);

    final BilstmPOSModel model = BilstmPOSTrainer.trainMultiTask(
        multiTaskStream, settings, null, null);
    final BilstmPOSTagger tagger = new BilstmPOSTagger(model);
    final String[] tags = tagger.tag(new String[] {"the", "cat", "barks"});

    assertNull(sample.feats());
    assertEquals(sample, multiTaskCorpus().get(0));
    assertArrayEquals(new String[] {"ADJ", "DET", "NOUN", "VERB"}, model.tags());
    assertArrayEquals(new String[] {"DET", "NOUN", "VERB"}, tags);
  }

  /**
   * Builds the multi-task corpus: the training corpus with universal tags, the
   * treebank tags as the auxiliary XPOS column, and a FEATS column on the plural
   * sentences only. One plural sentence carries an adjective, so the universal tag
   * inventory differs from the treebank one.
   *
   * @return The multi-task samples. Never {@code null} and never empty.
   */
  private static List<MultiTaskSample> multiTaskCorpus() {
    final List<MultiTaskSample> distinct = List.of(
        new MultiTaskSample(new String[] {"the", "dog", "barks"},
            new String[] {"DET", "NOUN", "VERB"}, new String[] {"DT", "NN", "VBZ"}, null),
        new MultiTaskSample(new String[] {"the", "cat", "sleeps"},
            new String[] {"DET", "NOUN", "VERB"}, new String[] {"DT", "NN", "VBZ"}, null),
        new MultiTaskSample(new String[] {"a", "bird", "sings"},
            new String[] {"DET", "NOUN", "VERB"}, new String[] {"DT", "NN", "VBZ"}, null),
        new MultiTaskSample(new String[] {"dogs", "bark"},
            new String[] {"NOUN", "VERB"}, new String[] {"NNS", "VBP"},
            new String[] {"Number=Plur", "Tense=Pres"}),
        new MultiTaskSample(new String[] {"old", "cats", "sleep"},
            new String[] {"ADJ", "NOUN", "VERB"}, new String[] {"JJ", "NNS", "VBP"},
            new String[] {"Degree=Pos", "Number=Plur", "Tense=Pres"}));
    final List<MultiTaskSample> corpus = new ArrayList<>();
    for (int i = 0; i < 40; i++) {
      corpus.addAll(distinct);
    }
    return corpus;
  }

  /**
   * Runs the manual's file listing with a trained model.
   *
   * @throws IOException If training, saving or loading fails.
   */
  @Test
  void testSaveAndLoadFile() throws IOException {
    final BilstmPOSModel model = trainedModel(false);
    final Path modelPath = temporary.resolve("pos-bilstm.bin");

    model.serialize(modelPath);

    final BilstmPOSTagger reloaded = new BilstmPOSTagger(
        BilstmPOSModel.load(modelPath));
    final String[] tags =
        reloaded.tag(new String[] {"the", "cat", "barks"});

    assertArrayEquals(new String[] {"DT", "NN", "VBZ"}, tags);
  }
}
