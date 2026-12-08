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
package opennlp.addons.eval;

import java.io.IOException;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Shared steps of the eval tests: the data locator of this JVM, the skip rules for absent data,
 * and the report step that writes the TSV, prints the summary and asserts every threshold.
 */
public final class EvalRuns {

  /** The system property naming the report directory; the pom points it at the build directory. */
  static final String OUT_PROPERTY = "opennlp.addons.eval.out";

  /** The data locator of this JVM. */
  public static final EvalData DATA = EvalData.fromEnvironment();

  /** The threshold of a metric that is recorded in the report but not gated. */
  public static final double RECORDED = 0.0;

  /** The prefix of every skip message, so a surefire report shows the reason at a glance. */
  public static final String SKIPPED = "skipped: ";

  /** The report directory when the pom does not set {@link #OUT_PROPERTY}. */
  private static final String DEFAULT_OUT = "target/eval-reports";

  /** The test resource that holds the fixture eval root. */
  private static final String FIXTURE_ROOT = "/opennlp/addons/eval/data";

  /** The download location of the OpenNLP 1.5 models, as core's tests use it. */
  public static final String V15_MODELS_URL =
      "https://downloads.sourceforge.net/project/opennlp/models-1.5/";

  /** The download location of the Universal Dependencies models, as core's DownloadUtil uses it. */
  public static final String UD_MODELS_URL = "https://dlcdn.apache.org/opennlp/models/ud-models-1.3/";

  /** The file name prefix of the Universal Dependencies models. */
  private static final String UD_MODEL_PREFIX = "opennlp-en-ud-ewt-";

  /** The first line of the license header that starts every text fixture. */
  static final String LICENSE_HEADER =
      "# Licensed to the Apache Software Foundation (ASF) under one or more";

  private EvalRuns() {
  }

  /**
   * Lays out the fixture eval root in a directory: small files in the layout of the real eval
   * root, which the fixture tests run each evaluation on. The text files in the test resources
   * start with the license header in {@code #} lines followed by a blank line, which the copies
   * leave out, so each copy is in the plain format its reader expects. The fixture root holds no
   * models; its model directory is a {@code models} subdirectory that does not exist.
   *
   * @param directory The empty directory to copy the fixture root into.
   * @return The locator of the copied fixture root.
   * @throws IOException Thrown if a fixture cannot be copied.
   */
  public static EvalData fixtures(Path directory) throws IOException {
    final URL resource = EvalRuns.class.getResource(FIXTURE_ROOT);
    if (resource == null) {
      throw new IllegalStateException("missing test resource " + FIXTURE_ROOT);
    }
    final Path source;
    try {
      source = Path.of(resource.toURI());
    } catch (URISyntaxException e) {
      throw new IllegalStateException("bad test resource location " + resource, e);
    }
    final List<Path> files;
    try (Stream<Path> walk = Files.walk(source)) {
      files = walk.filter(Files::isRegularFile).sorted().toList();
    }
    for (final Path file : files) {
      final Path target = directory.resolve(source.relativize(file).toString());
      Files.createDirectories(target.getParent());
      Files.write(target, withoutLicenseHeader(Files.readAllBytes(file)));
    }
    return new EvalData(directory, directory.resolve("models"));
  }

  /**
   * Removes the license header of a fixture: when the content starts with
   * {@link #LICENSE_HEADER}, the leading {@code #} lines and the blank line after them.
   *
   * @param content The fixture bytes.
   * @return The bytes after the header, or {@code content} when it has no header.
   */
  static byte[] withoutLicenseHeader(byte[] content) {
    final byte[] header = LICENSE_HEADER.getBytes(StandardCharsets.UTF_8);
    if (content.length < header.length
        || !Arrays.equals(content, 0, header.length, header, 0, header.length)) {
      return content;
    }
    int start = 0;
    while (start < content.length && content[start] == '#') {
      start = nextLine(content, start);
    }
    if (start < content.length && (content[start] == '\n' || content[start] == '\r')) {
      start = nextLine(content, start);
    }
    return Arrays.copyOfRange(content, start, content.length);
  }

  /** {@return the offset after the line feed that ends the line at {@code start}} */
  private static int nextLine(byte[] content, int start) {
    int i = start;
    while (i < content.length && content[i] != '\n') {
      i++;
    }
    return Math.min(i + 1, content.length);
  }

  /**
   * Skips the calling test unless the directory exists, with a message that names the
   * directory, the settings that move the eval root and how to get the data.
   *
   * @param directory The directory the evaluation needs.
   * @param source How to get the data, for the skip message.
   * @return The directory, for chaining.
   */
  public static Path assumeDirectory(Path directory, String source) {
    assumeTrue(Files.isDirectory(directory),
        SKIPPED + "eval data directory not found: " + directory + " (set -D"
            + EvalData.DIRECTORY_PROPERTY + " or " + EvalData.DIRECTORY_VARIABLE + "); "
            + source);
    return directory;
  }

  /**
   * Skips the calling test unless the file exists, with a message that names the file and how
   * to get it.
   *
   * @param file The file the evaluation needs.
   * @param source How to get the file, for the skip message.
   * @return The file, for chaining.
   */
  public static Path assumeFile(Path file, String source) {
    assumeTrue(Files.isRegularFile(file), SKIPPED + "eval file not found: " + file + "; "
        + source);
    return file;
  }

  /**
   * Skips the calling test unless every named model file is in the model directory, with a
   * message that names the first missing model and where to download it.
   *
   * @param data The data locator whose model directory is checked.
   * @param fileNames The model file names.
   */
  public static void assumeModels(EvalData data, String... fileNames) {
    for (final String fileName : fileNames) {
      final Path model = data.model(fileName);
      assumeTrue(Files.isRegularFile(model), SKIPPED + "model not found: " + model
          + "; download " + modelSource(fileName) + fileName + " into " + data.models());
    }
  }

  /**
   * Names the download location of a model: the Universal Dependencies models of the 1.3
   * release for an {@code opennlp-en-ud-ewt} file, else the OpenNLP 1.5 models.
   *
   * @param fileName The model file name.
   * @return The base URL, ending in a slash.
   */
  static String modelSource(String fileName) {
    return fileName.startsWith(UD_MODEL_PREFIX) ? UD_MODELS_URL : V15_MODELS_URL;
  }

  /**
   * Writes the reports of one evaluation, prints one summary line per metric, and fails the
   * test if a threshold was missed.
   *
   * @param evaluation The evaluation name; the report file is {@code <evaluation>.tsv}.
   * @param reports The measured metrics.
   * @throws IOException Thrown if the report cannot be written.
   */
  public static void finish(String evaluation, List<EvalReport> reports) throws IOException {
    final Path out = Path.of(System.getProperty(OUT_PROPERTY, DEFAULT_OUT))
        .resolve(evaluation + ".tsv");
    EvalReport.write(out, reports);
    final List<String> failed = new ArrayList<>();
    for (final EvalReport report : reports) {
      System.out.println("[" + evaluation + "] " + report.summary());
      if (!report.pass()) {
        failed.add(report.summary());
      }
    }
    System.out.println("[" + evaluation + "] report written to " + out);
    assertTrue(failed.isEmpty(), evaluation + " missed " + failed.size() + " threshold(s): "
        + failed);
  }
}
