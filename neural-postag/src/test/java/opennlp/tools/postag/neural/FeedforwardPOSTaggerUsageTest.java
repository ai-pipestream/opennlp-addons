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
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.postag.POSEvaluator;
import opennlp.tools.postag.POSSample;
import opennlp.tools.postag.WordTagSampleStream;
import opennlp.tools.postag.neural.FeedforwardPOSTrainer.Settings;
import opennlp.tools.util.InputStreamFactory;
import opennlp.tools.util.ObjectStream;
import opennlp.tools.util.ObjectStreamUtils;
import opennlp.tools.util.PlainTextByLineStream;
import opennlp.tools.util.Sequence;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the code listings of the feedforward tagger section of the user manual, one
 * test per listing: train and tag, train from a file and evaluate, read the tag
 * probabilities, train with pretrained word vectors, and save and load a model. The
 * corpus lives inside the test and the seed is fixed, so the asserted tags are the
 * exact output of a reproducible training run.
 */
public class FeedforwardPOSTaggerUsageTest {

  @TempDir
  Path temporary;

  /**
   * Small settings without dropout, so the tiny training run converges.
   *
   * @return The settings of the manual's first listing.
   */
  private static Settings settings() {
    // embeddingSize, hiddenSize, epochs, batchSize, learningRate,
    // l2, dropout, wordCutoff, suffixCutoff, seed
    final Settings settings =
        new Settings(16, 32, 80, 32, 0.05, 0.0, 0.0, 1, 1, 17L);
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
   * @return The trained model.
   * @throws IOException If reading the in-memory samples fails.
   */
  private static FeedforwardPOSModel trainedModel() throws IOException {
    return FeedforwardPOSTrainer.train(ObjectStreamUtils.createObjectStream(corpus()),
        settings());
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

    final FeedforwardPOSModel model =
        FeedforwardPOSTrainer.train(sampleStream, settings);
    final FeedforwardPOSTagger tagger = new FeedforwardPOSTagger(model);

    final String[] tags = tagger.tag(new String[] {"the", "cat", "barks"});

    // "cat" only occurred before "sleeps" and "barks" only after "dog" in training.
    assertArrayEquals(new String[] {"DT", "NN", "VBZ"}, tags);
    assertArrayEquals(new String[] {"NNS", "VBP"},
        tagger.tag(new String[] {"dogs", "bark"}));
  }

  /**
   * Runs the manual's file listing: train from a file in the OpenNLP
   * {@code word_tag} format with the default settings, then measure the word accuracy
   * on a held-out file with the core {@link POSEvaluator}.
   *
   * @throws IOException If writing, training or evaluating fails.
   */
  @Test
  void testTrainAndEvaluateFromFiles() throws IOException {
    final StringBuilder training = new StringBuilder();
    for (int i = 0; i < 200; i++) {
      training.append("the_DT dog_NN barks_VBZ\n")
          .append("the_DT cat_NN sleeps_VBZ\n")
          .append("dogs_NNS bark_VBP\n");
    }
    final Path trainFile = temporary.resolve("en-pos.train");
    final Path testFile = temporary.resolve("en-pos.test");
    Files.writeString(trainFile, training, UTF_8);
    Files.writeString(testFile, "the_DT cat_NN barks_VBZ\ncats_NNS bark_VBP\n", UTF_8);

    final InputStreamFactory trainData =
        () -> Files.newInputStream(trainFile);
    final FeedforwardPOSModel model;
    try (ObjectStream<POSSample> samples = new WordTagSampleStream(
        new PlainTextByLineStream(trainData, UTF_8))) {
      model = FeedforwardPOSTrainer.train(
          samples, Settings.defaults());
    }

    final FeedforwardPOSTagger tagger = new FeedforwardPOSTagger(model);
    final POSEvaluator evaluator = new POSEvaluator(tagger);
    final InputStreamFactory testData =
        () -> Files.newInputStream(testFile);
    try (ObjectStream<POSSample> samples = new WordTagSampleStream(
        new PlainTextByLineStream(testData, UTF_8))) {
      evaluator.evaluate(samples);
    }
    final double accuracy = evaluator.getWordAccuracy();

    // "cats" never occurred in training: four of five tokens are known.
    assertEquals(5, evaluator.getWordCount());
    assertEquals(1.0, accuracy);
  }

  /**
   * Runs the manual's confidence listing: the greedy tagging comes back from
   * {@code topKSequences} as a single scored {@link Sequence} whose probabilities are
   * one per token, each in {@code (0, 1]}, and whose score is exactly the sum of the
   * logs of those probabilities.
   *
   * @throws IOException If reading the in-memory samples fails.
   */
  @Test
  void testReadTaggingConfidences() throws IOException {
    final FeedforwardPOSTagger tagger = new FeedforwardPOSTagger(trainedModel());

    final String[] sentence = {"the", "cat", "barks"};
    final Sequence[] sequences = tagger.topKSequences(sentence);
    final Sequence best = sequences[0];
    final double[] probs = best.getProbs();

    assertEquals(1, sequences.length, "the greedy decoder returns exactly one sequence");
    assertEquals(List.of("DT", "NN", "VBZ"), best.getOutcomes());
    assertEquals(3, probs.length);
    double logSum = 0.0d;
    for (final double prob : probs) {
      assertTrue(prob > 0.0d && prob <= 1.0d,
          "a tag probability must lie in (0, 1] but was " + prob);
      logSum += StrictMath.log(prob);
    }
    assertEquals(logSum, best.getScore(), 1e-9d,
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

    final FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
        sampleStream, settings, wordVectors, List.of("puppies"));

    final boolean stored = model.usesPretrainedVectors();
    final FeedforwardPOSTagger tagger = new FeedforwardPOSTagger(model);
    final String[] tags = tagger.tag(new String[] {"puppies", "bark"});

    assertTrue(stored);
    assertArrayEquals(new String[] {"NNS", "VBP"}, tags);
  }

  /**
   * Runs the manual's file example with a trained model.
   *
   * @throws IOException If training, saving or loading fails.
   */
  @Test
  void testSaveAndLoadFile() throws IOException {
    final FeedforwardPOSModel model = trainedModel();
    final Path modelPath = temporary.resolve("pos-feedforward.bin");

    try (OutputStream out = Files.newOutputStream(modelPath)) {
      model.serialize(out);
    }

    final FeedforwardPOSTagger reloaded = new FeedforwardPOSTagger(
        FeedforwardPOSModel.load(modelPath));

    final String[] tags = reloaded.tag(new String[] {"the", "cat", "barks"});

    assertArrayEquals(new String[] {"DT", "NN", "VBZ"}, tags);
  }
}
