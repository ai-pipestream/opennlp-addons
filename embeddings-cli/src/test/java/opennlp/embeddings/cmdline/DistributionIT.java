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
package opennlp.embeddings.cmdline;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;
import org.junit.jupiter.api.io.TempDir;

import opennlp.embeddings.CommandLineFixtures;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Runs the packaged launchers with only the dependencies shipped in the archive. */
class DistributionIT {

  @Test
  @EnabledOnOs({OS.LINUX, OS.MAC})
  void launchesFromDirectoryWithSpaces(@TempDir Path temp) throws Exception {
    final Path home = install(temp);
    assertTrue(Files.isRegularFile(home.resolve("bin/embeddings.bat")));
    assertTrue(Files.isRegularFile(home.resolve("bin/opennlp-embeddings.bat")));
    assertTrue(Files.isRegularFile(home.resolve("LICENSE")));
    assertTrue(Files.isRegularFile(home.resolve("NOTICE")));
    final String listing = run(home, temp, Map.of(), "opennlp-embeddings", 0);
    assertTrue(listing.contains("AssembleModel"), listing);
    assertTrue(listing.contains("DistillModel"), listing);
    final String help = run(home, temp, Map.of(), "embeddings", 0, "DistillModel", "help");
    assertTrue(help.contains("-teacher"), help);
    assertTrue(help.contains("-pcaDims"), help);
    final String error = run(home, temp, Map.of(), "opennlp-embeddings", 1, "UnknownCommand");
    assertTrue(error.contains("UnknownCommand"), error);
  }

  /**
   * The exit codes the manual lists: 1 for an argument error, which prints the help of the
   * tool, and -1, which a POSIX shell reports as 255, for a term file that cannot be read.
   */
  @Test
  @EnabledOnOs({OS.LINUX, OS.MAC})
  void exitsWithTheCodeOfTheError(@TempDir Path temp) throws Exception {
    final Path home = install(temp);

    final String usage = run(home, temp, Map.of(), "opennlp-embeddings", 1,
        "DistillModel", "-teacher", "teacher");
    final String unreadable = run(home, temp, Map.of(), "opennlp-embeddings", 255,
        "DistillModel", "-teacher", "teacher", "-out", "model", "-terms", "terms.tsv");

    assertTrue(usage.contains("Missing mandatory parameter: -out\nUsage: opennlp-embeddings "
        + "DistillModel "), usage);
    assertTrue(unreadable.contains("The term file does not exist! Path: "
        + temp.resolve("terms.tsv")), unreadable);
  }

  /**
   * Distills a local teacher and assembles a SentencePiece model with only the libraries of the
   * archive, so ONNX Runtime and the SentencePiece runtime must both be shipped.
   */
  @Test
  @EnabledOnOs({OS.LINUX, OS.MAC})
  void distillsAndAssemblesWithTheArchiveLibraries(@TempDir Path temp) throws Exception {
    final Path home = install(temp);
    CommandLineFixtures.writeLookupTeacher(temp.resolve("teacher"));
    CommandLineFixtures.writeSentencePieceDistillation(
        Files.createDirectories(temp.resolve("multilingual")), List.of());

    final String distilled = run(home, temp, Map.of(), "opennlp-embeddings", 0,
        "DistillModel", "-teacher", "teacher", "-out", "static-model", "-pcaDims", "2");
    final String assembled = run(home, temp, Map.of(), "opennlp-embeddings", 0,
        "AssembleModel", "-modelDir", "multilingual");

    assertTrue(distilled.contains("Distilled and verified a WordPiece model: 6 rows, "
        + "4d -> 2d, PCA kept 100.0% of the variance"), distilled);
    assertTrue(assembled.contains("Assembled and verified a SentencePiece model: 298 rows, "
        + "dimension 4"), assembled);
  }

  /**
   * JAVA_HEAP sets the maximum heap of the JVM the launcher starts, as it does for the core
   * opennlp launcher. A value the JVM rejects shows that it arrives as {@code -Xmx}.
   */
  @Test
  @EnabledOnOs({OS.LINUX, OS.MAC})
  void passesJavaHeapToTheJvm(@TempDir Path temp) throws Exception {
    final Path home = install(temp);

    final String output =
        run(home, temp, Map.of("JAVA_HEAP", "lots"), "opennlp-embeddings", 1);

    assertTrue(output.contains("-Xmxlots"), output);
  }

  /**
   * The Windows launchers run from a path with spaces and find their libraries next to
   * themselves, also when OPENNLP_HOME names another installation, such as the core OpenNLP
   * distribution.
   */
  @Test
  @EnabledOnOs(OS.WINDOWS)
  void windowsLaunchersIgnoreAnotherOpennlpHome(@TempDir Path temp) throws Exception {
    final Path home = install(temp);
    final Path core = Files.createDirectories(temp.resolve("core").resolve("lib")).getParent();
    final Map<String, String> environment = Map.of("OPENNLP_HOME", core.toString());

    final String listing = run(home, temp, environment, "opennlp-embeddings.bat", 0);
    final String help = run(home, temp, environment, "embeddings.bat", 0, "DistillModel", "help");

    assertTrue(listing.contains("DistillModel"), listing);
    assertTrue(help.contains("Usage: opennlp-embeddings DistillModel "), help);
  }

  /**
   * Extracts the CLI binary archive into a directory whose path contains spaces.
   *
   * @param temp The test directory.
   * @return The installation directory, the top directory of the archive.
   * @throws IOException Thrown if the archive cannot be found or extracted.
   */
  private Path install(Path temp) throws IOException {
    final Path archive;
    try (var files = Files.list(Path.of("target"))) {
      archive = files.filter(file -> file.getFileName().toString().endsWith("-bin.zip"))
          .findFirst().orElseThrow(() -> new AssertionError("Missing CLI binary archive"));
    }
    final Path install = Files.createDirectories(temp.resolve("installation with spaces"));
    unpack(archive, install);
    try (var files = Files.list(install)) {
      return files.filter(Files::isDirectory).findFirst().orElseThrow();
    }
  }

  /** Extracts the locally built archive, rejecting entries outside the installation. */
  private void unpack(Path archive, Path install) throws IOException {
    try (var zip = new ZipInputStream(Files.newInputStream(archive))) {
      ZipEntry entry;
      while ((entry = zip.getNextEntry()) != null) {
        final Path target = install.resolve(entry.getName()).normalize();
        assertTrue(target.startsWith(install), entry.getName());
        if (entry.isDirectory()) {
          Files.createDirectories(target);
        } else {
          Files.createDirectories(target.getParent());
          Files.copy(zip, target);
        }
      }
    }
  }

  /**
   * Runs a launcher outside the build tree and returns its combined console output.
   *
   * @param home        The installation directory.
   * @param temp        The working directory.
   * @param environment Variables to set for the launcher.
   * @param launcher    The launcher name in {@code bin}; a {@code .bat} launcher runs through
   *                    {@code cmd}, any other through {@code sh}.
   * @param exitCode    The exit code the launcher must end with.
   * @param arguments   The launcher arguments.
   * @return The standard output and standard error of the launcher.
   * @throws Exception Thrown if the launcher cannot run or does not end in time.
   */
  private String run(Path home, Path temp, Map<String, String> environment, String launcher,
                     int exitCode, String... arguments) throws Exception {
    final List<String> command = new ArrayList<>();
    if (launcher.endsWith(".bat")) {
      command.add("cmd");
      command.add("/c");
    } else {
      command.add("sh");
    }
    command.add(home.resolve("bin").resolve(launcher).toString());
    command.addAll(List.of(arguments));
    final Path output = Files.createTempFile(temp, "cli-", ".log");
    final var builder = new ProcessBuilder(command).directory(temp.toFile())
        .redirectErrorStream(true).redirectOutput(output.toFile());
    builder.environment().remove("CLASSPATH");
    builder.environment().remove("JAVACMD");
    builder.environment().remove("JAVA_CMD");
    builder.environment().remove("OPENNLP_HOME");
    builder.environment().remove("JAVA_HEAP");
    builder.environment().put("JAVA_HOME", System.getProperty("java.home"));
    builder.environment().putAll(environment);
    final Process process = builder.start();
    try {
      assertTrue(process.waitFor(30, TimeUnit.SECONDS), "CLI process timed out");
      final String text = Files.readString(output);
      assertEquals(exitCode, process.exitValue(), text);
      return text;
    } finally {
      if (process.isAlive()) {
        process.destroyForcibly();
      }
    }
  }
}
