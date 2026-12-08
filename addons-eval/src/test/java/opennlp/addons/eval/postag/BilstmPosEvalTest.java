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
package opennlp.addons.eval.postag;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.addons.eval.EvalReport;
import opennlp.addons.eval.EvalRuns;
import opennlp.tools.formats.conllu.ConlluPOSSampleStream;
import opennlp.tools.formats.conllu.ConlluStream;
import opennlp.tools.formats.conllu.ConlluTagset;
import opennlp.tools.postag.POSEvaluator;
import opennlp.tools.postag.POSSample;
import opennlp.tools.postag.neural.BilstmPOSModel;
import opennlp.tools.postag.neural.BilstmPOSTagger;
import opennlp.tools.postag.neural.BilstmPOSTrainer;
import opennlp.tools.util.MarkableFileInputStreamFactory;
import opennlp.tools.util.ObjectStream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Trains the BiLSTM tagger of neural-postag on a Universal Dependencies treebank and scores
 * its UPOS word accuracy on the treebank's test split with core's {@link POSEvaluator}.
 *
 * <p>Data: {@code <eval root>/ud/train.conllu} and {@code test.conllu}, a UD treebank's
 * splits renamed or linked (for example {@code en_ewt-ud-train.conllu} and
 * {@code en_ewt-ud-test.conllu}). The samples come from core's {@link ConlluStream}, which
 * merges a multiword token into its surface form; the neural-postag eval test reads the
 * syntactic words instead, so the two figures differ slightly on treebanks with contractions.
 * Moving that word-based stream into neural-postag's main code is listed as a follow-up in
 * the README.</p>
 *
 * <p>Training uses {@link BilstmPOSTrainer.Settings#defaults()}; on UD English EWT with four
 * threads it takes about 23 minutes and the accuracy is 0.9450. Its worker count is the
 * number of processors, which can change the last bits of the weights, so the model column
 * of the report names it. The threshold is the regression floor of the neural-postag eval
 * test; the TSV report carries the measured accuracy.</p>
 */
class BilstmPosEvalTest {

  static final String DATASET = "ud";
  static final String TRAIN_FILE = "train.conllu";
  static final String TEST_FILE = "test.conllu";

  /** How to get the data, for the skip messages. */
  static final String SOURCE = "link the train and test splits of a Universal Dependencies "
      + "treebank, such as UD_English-EWT from "
      + "https://github.com/UniversalDependencies/UD_English-EWT, as " + TRAIN_FILE + " and "
      + TEST_FILE;

  /** Far below any plausible UPOS result; it catches a broken tagger, not a weaker one. */
  static final double MIN_ACCURACY = 0.85;

  @Test
  void testBilstmUposAccuracy() throws IOException {
    final Path dataset = EvalRuns.assumeDirectory(EvalRuns.DATA.dataset(DATASET), SOURCE);
    final Path trainFile = EvalRuns.assumeFile(dataset.resolve(TRAIN_FILE), SOURCE);
    final Path testFile = EvalRuns.assumeFile(dataset.resolve(TEST_FILE), SOURCE);
    EvalRuns.finish(DATASET, evaluate(trainFile, testFile, BilstmPOSTrainer.Settings.defaults()));
  }

  @Test
  void testFixtureTreebankWithSmallSettings(@TempDir Path root) throws IOException {
    final Path dataset = EvalRuns.fixtures(root).dataset(DATASET);
    final BilstmPOSTrainer.Settings settings = new BilstmPOSTrainer.Settings(16, 8, 8, 16, 30,
        2, 1e-2, 5.0, 0.0, 1, 20, 17L, 1, 0.0, 0, false, 1, 0.0, 0.0, 1.0, 0.0, false);
    final List<EvalReport> reports =
        evaluate(dataset.resolve(TRAIN_FILE), dataset.resolve(TEST_FILE), settings);
    final String model = "bilstm h16 e30 seed17 threads1";
    assertEquals(List.of("upos.accuracy", "test.words", "train.seconds"),
        reports.stream().map(EvalReport::metric).toList());
    assertEquals(model, reports.get(0).model());
    // Every test word occurs in training with the same tag; the contraction "didn't" counts
    // as one word tagged AUX+PART.
    assertEquals(EvalReport.atLeast("upos.accuracy", DATASET, model, 1.0, MIN_ACCURACY),
        reports.get(0));
    assertEquals(EvalReport.atLeast("test.words", DATASET, model, 11, 1.0), reports.get(1));
  }

  /**
   * Trains the tagger on one CoNLL-U file and scores it on another.
   *
   * @param trainFile The training split.
   * @param testFile The test split.
   * @param settings The training settings.
   * @return The reports: UPOS word accuracy, test word count and training time.
   * @throws IOException Thrown if a file cannot be read.
   */
  static List<EvalReport> evaluate(Path trainFile, Path testFile,
      BilstmPOSTrainer.Settings settings) throws IOException {
    final long trainStart = System.nanoTime();
    final BilstmPOSModel model;
    try (ObjectStream<POSSample> train = samples(trainFile)) {
      model = BilstmPOSTrainer.train(train, settings);
    }
    final double trainSeconds = (System.nanoTime() - trainStart) / 1e9;

    final POSEvaluator evaluator = new POSEvaluator(new BilstmPOSTagger(model));
    try (ObjectStream<POSSample> test = samples(testFile)) {
      evaluator.evaluate(test);
    }
    final String modelName = "bilstm h" + settings.hiddenSize() + " e" + settings.epochs()
        + " seed" + settings.seed() + " threads" + settings.threads();
    return List.of(
        EvalReport.atLeast("upos.accuracy", DATASET, modelName,
            evaluator.getWordAccuracy(), MIN_ACCURACY),
        EvalReport.atLeast("test.words", DATASET, modelName, evaluator.getWordCount(), 1.0),
        EvalReport.atLeast("train.seconds", DATASET, modelName, trainSeconds, EvalRuns.RECORDED));
  }

  /**
   * Opens a CoNLL-U file as UPOS samples.
   *
   * @param conllu The CoNLL-U file.
   * @return The stream; the caller closes it.
   * @throws IOException Thrown if the file cannot be opened.
   */
  private static ObjectStream<POSSample> samples(Path conllu) throws IOException {
    return new ConlluPOSSampleStream(
        new ConlluStream(new MarkableFileInputStreamFactory(conllu.toFile())), ConlluTagset.U);
  }
}
