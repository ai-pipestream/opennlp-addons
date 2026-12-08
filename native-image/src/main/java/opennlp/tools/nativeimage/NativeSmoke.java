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

package opennlp.tools.nativeimage;

import java.io.IOException;
import java.io.InputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import opennlp.tools.namefind.NameFinderME;
import opennlp.tools.namefind.TokenNameFinderModel;
import opennlp.tools.postag.POSModel;
import opennlp.tools.postag.POSTaggerME;
import opennlp.tools.sentdetect.SentenceDetectorME;
import opennlp.tools.sentdetect.SentenceModel;
import opennlp.tools.stemmer.snowball.SnowballStemmer;
import opennlp.tools.stopword.StopwordLists;
import opennlp.tools.tokenize.TokenizerME;
import opennlp.tools.tokenize.TokenizerModel;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.Version;

/**
 * Smoke test for a GraalVM native image of OpenNLP.
 * <p>
 * Loads a sentence, tokenizer, POS and name finder model from the directory
 * given as the only argument, runs the four components over a fixed text and
 * checks the results, then checks the stopword lists and Snowball stemmers that
 * core reads or looks up by name. Prints an {@code OK} line when every check
 * passes; otherwise prints a {@code FAIL} line for each failed check and exits
 * with status {@value #EXIT_FAILED}, so that a CI job fails when a code path
 * stops working in the image. A missing or blank argument, a directory that
 * does not exist and missing model files are reported on the error stream with
 * exit status {@value #EXIT_USAGE}, before any check runs.
 * <p>
 * Expected files in the model directory:
 * <ul>
 *   <li>{@code opennlp-en-ud-ewt-sentence-1.3-2.5.4.bin}</li>
 *   <li>{@code opennlp-en-ud-ewt-tokens-1.3-2.5.4.bin}</li>
 *   <li>{@code opennlp-en-ud-ewt-pos-1.3-2.5.4.bin}</li>
 *   <li>{@code en-ner-person.bin}</li>
 * </ul>
 * The expected tokens and tags are those of these models.
 */
public final class NativeSmoke {

  static final String SENTENCE_MODEL = "opennlp-en-ud-ewt-sentence-1.3-2.5.4.bin";
  static final String TOKENIZER_MODEL = "opennlp-en-ud-ewt-tokens-1.3-2.5.4.bin";
  static final String POS_MODEL = "opennlp-en-ud-ewt-pos-1.3-2.5.4.bin";
  static final String NER_MODEL = "en-ner-person.bin";

  /** The model files the smoke test loads, in the order it loads them. */
  static final List<String> MODELS = List.of(SENTENCE_MODEL, TOKENIZER_MODEL, POS_MODEL, NER_MODEL);

  static final String TEXT = "Pierre Vinken, 61 years old, will join the board as a nonexecutive director. "
      + "Mr. Vinken is chairman of Elsevier N.V., the Dutch publishing group.";

  /** The exit status when every check passed. */
  static final int EXIT_OK = 0;

  /** The exit status when a check failed. */
  static final int EXIT_FAILED = 1;

  /** The exit status when the arguments are wrong. */
  static final int EXIT_USAGE = 2;

  static final String USAGE = "usage: " + NativeSmoke.class.getSimpleName() + " <model directory>";

  static final String FAIL = "FAIL: ";

  static final String NO_DIRECTORY = "no model directory at ";

  static final String MISSING_MODELS = "missing model files in ";

  private NativeSmoke() {
  }

  /**
   * Runs the smoke test and exits with a status other than {@value #EXIT_OK} when it fails.
   *
   * @param args The model directory as the only argument.
   */
  public static void main(String[] args) {
    final int status = run(args, System.out, System.err);
    if (status != EXIT_OK) {
      System.exit(status);
    }
  }

  /**
   * Runs the smoke test.
   *
   * @param args The model directory as the only argument.
   * @param out Receives the results and the {@code OK} or {@code FAIL} lines.
   * @param err Receives the usage line, the argument errors and the stack trace of an
   *            unexpected exception.
   * @return The exit status: {@value #EXIT_OK}, {@value #EXIT_FAILED} or {@value #EXIT_USAGE}.
   */
  static int run(String[] args, PrintStream out, PrintStream err) {
    if (args.length != 1 || StringUtil.isUnicodeBlank(args[0])) {
      err.println(USAGE);
      return EXIT_USAGE;
    }
    final Path dir = Path.of(args[0]);
    if (!Files.isDirectory(dir)) {
      err.println(NO_DIRECTORY + dir.toAbsolutePath());
      return EXIT_USAGE;
    }
    final List<String> missing = MODELS.stream()
        .filter(model -> !Files.isRegularFile(dir.resolve(model))).toList();
    if (!missing.isEmpty()) {
      err.println(MISSING_MODELS + dir.toAbsolutePath() + ": " + String.join(", ", missing));
      return EXIT_USAGE;
    }
    final List<String> failures = new ArrayList<>();
    try {
      checkModels(dir, failures, out);
      checkBundledResources(failures, out);
    } catch (Exception e) {
      failures.add("exception: " + e);
      e.printStackTrace(err);
    }
    if (failures.isEmpty()) {
      out.println("OK: OpenNLP " + Version.currentVersion() + " smoke test passed"
          + (inImage() ? " in a native image" : " on the JVM"));
      return EXIT_OK;
    }
    for (String failure : failures) {
      out.println(FAIL + failure);
    }
    return EXIT_FAILED;
  }

  /**
   * Loads the models and runs the components, collecting the failed checks.
   *
   * @param dir The directory holding the model files.
   * @param failures Receives one message per failed check.
   * @param out Receives the results.
   * @throws IOException Thrown if a model file cannot be read or holds no valid model.
   */
  private static void checkModels(Path dir, List<String> failures, PrintStream out)
      throws IOException {
    final SentenceModel sentenceModel = load(dir, SENTENCE_MODEL, SentenceModel::new);
    final TokenizerModel tokenizerModel = load(dir, TOKENIZER_MODEL, TokenizerModel::new);
    final POSModel posModel = load(dir, POS_MODEL, POSModel::new);
    final TokenNameFinderModel nerModel = load(dir, NER_MODEL, TokenNameFinderModel::new);

    final String[] sentences = new SentenceDetectorME(sentenceModel).sentDetect(TEXT);
    out.println("sentences: " + Arrays.toString(sentences));
    check(failures, sentences.length == 2, "expected 2 sentences, got " + sentences.length);
    check(failures, sentences.length > 0 && sentences[0].startsWith("Pierre Vinken"),
        "first sentence should start with the name");

    final String[] tokens = new TokenizerME(tokenizerModel).tokenize(sentences[0]);
    out.println("tokens: " + Arrays.toString(tokens));
    check(failures, tokens.length == 16, "expected 16 tokens, got " + tokens.length);
    check(failures, Arrays.asList(tokens).contains("61"), "tokens should contain 61");
    check(failures, Arrays.asList(tokens).contains(","), "the comma should be its own token");

    final String[] tags = new POSTaggerME(posModel).tag(tokens);
    out.println("tags: " + Arrays.toString(tags));
    check(failures, tags.length == tokens.length, "one tag per token");
    check(failures, tags.length > 1 && "PROPN".equals(tags[1]), "Vinken should be tagged PROPN");
    check(failures, Arrays.asList(tags).contains("NUM"), "61 should be tagged NUM");

    final NameFinderME nameFinder = new NameFinderME(nerModel);
    final Span[] names = nameFinder.find(tokens);
    nameFinder.clearAdaptiveData();
    final List<String> found = Arrays.asList(Span.spansToStrings(names, tokens));
    out.println("names: " + found);
    check(failures, found.contains("Pierre Vinken"), "the person name should be found");
  }

  /**
   * Checks the bundled resources and routines core reads or looks up by a name computed at run
   * time, which need reachability metadata in an image. Needs no model.
   *
   * @param failures Receives one message per failed check.
   * @param out Receives the results.
   */
  static void checkBundledResources(List<String> failures, PrintStream out) {
    check(failures, StopwordLists.forLanguage("en").isStopword("the"),
        "bundled English stopword list should be readable");
    check(failures, StopwordLists.forLanguage("de").isStopword("und"),
        "bundled German stopword list should be readable");

    // the Finnish and Indonesian Snowball stemmers find their routines through method handles
    final String finnish = new SnowballStemmer(SnowballStemmer.ALGORITHM.FINNISH).stem("taloissakin")
        .toString();
    final String indonesian = new SnowballStemmer(SnowballStemmer.ALGORITHM.INDONESIAN)
        .stem("bermainlah").toString();
    out.println("stems: " + finnish + ", " + indonesian);
    check(failures, "talo".equals(finnish), "the Finnish stemmer should stem taloissakin to talo");
    check(failures, "main".equals(indonesian), "the Indonesian stemmer should stem bermainlah to main");
  }

  /**
   * Reads one model file.
   *
   * @param dir The model directory.
   * @param name The file name inside {@code dir}.
   * @param reader The model constructor to apply to the stream.
   * @param <T> The model type.
   * @return The model.
   * @throws IOException Thrown if the file cannot be read or holds no valid model.
   */
  private static <T> T load(Path dir, String name, ModelReader<T> reader) throws IOException {
    try (InputStream in = Files.newInputStream(dir.resolve(name))) {
      return reader.read(in);
    }
  }

  /** {@return whether this code runs in a native image, from the property the image builder sets} */
  private static boolean inImage() {
    return System.getProperty("org.graalvm.nativeimage.imagecode") != null;
  }

  /** Reads a model from a stream; the model constructors that take an {@link InputStream}. */
  @FunctionalInterface
  private interface ModelReader<T> {

    /**
     * Reads a model.
     *
     * @param in The stream to read from.
     * @return The model.
     * @throws IOException Thrown if the stream cannot be read or holds no valid model.
     */
    T read(InputStream in) throws IOException;
  }

  /**
   * Records a failed check.
   *
   * @param failures Receives {@code message} when the condition is false.
   * @param condition The result of the check.
   * @param message Describes the failed check.
   */
  private static void check(List<String> failures, boolean condition, String message) {
    if (!condition) {
      failures.add(message);
    }
  }
}
