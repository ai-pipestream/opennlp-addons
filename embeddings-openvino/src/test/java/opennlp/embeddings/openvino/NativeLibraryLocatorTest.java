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

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static org.junit.jupiter.api.Assertions.assertEquals;

class NativeLibraryLocatorTest {

  private static final String FILE = "libopenvino_c.so";

  @TempDir
  Path dir;

  private static NativeLibraryLocator locator(final Map<String, String> environment,
      final String libraryPath) {
    return new NativeLibraryLocator(environment::get, libraryPath, "amd64", FILE);
  }

  private Path library(final String directory) throws IOException {
    final Path file = dir.resolve(directory).resolve(FILE);
    Files.createDirectories(file.getParent());
    return Files.createFile(file);
  }

  @Test
  void candidatesFollowTheDocumentedOrder() {
    final NativeLibraryLocator locator = locator(Map.of(
        NativeLibraryLocator.LIBRARY_DIR_VARIABLE, "/env/lib",
        NativeLibraryLocator.INSTALL_DIR_VARIABLE, "/opt/openvino"),
        "/first" + File.pathSeparator + "/second");
    assertEquals(List.of(Path.of("/env/lib", FILE),
        Path.of("/opt/openvino/runtime/lib/intel64", FILE), Path.of("/first", FILE),
        Path.of("/second", FILE)), locator.candidates(null));
  }

  @Test
  void theLibraryDirOptionIsTheOnlyCandidate() {
    final NativeLibraryLocator locator =
        locator(Map.of(NativeLibraryLocator.LIBRARY_DIR_VARIABLE, "/env/lib"), "/first");
    assertEquals(List.of(Path.of("/option", FILE)), locator.candidates(Path.of("/option")));
  }

  @Test
  void blankAndMissingEntriesAreSkipped() {
    final NativeLibraryLocator locator = locator(Map.of(
        NativeLibraryLocator.LIBRARY_DIR_VARIABLE, " ",
        NativeLibraryLocator.INSTALL_DIR_VARIABLE, ""),
        File.pathSeparator + "/only" + File.pathSeparator);
    assertEquals(List.of(Path.of("/only", FILE)), locator.candidates(null));
    assertEquals(List.of(), locator(Map.of(), null).candidates(null));
  }

  @Test
  void entriesThatAreNotPathsAreSkipped() {
    final NativeLibraryLocator locator = locator(
        Map.of(NativeLibraryLocator.LIBRARY_DIR_VARIABLE, "/env\u0000lib",
            NativeLibraryLocator.INSTALL_DIR_VARIABLE, "/opt\u0000openvino"),
        "/bad\u0000entry" + File.pathSeparator + "/good");
    assertEquals(List.of(Path.of("/good", FILE)), locator.candidates(null));
  }

  @Test
  void locateReturnsTheFirstCandidateThatExists() throws IOException {
    final Path installed = library("install/runtime/lib/intel64");
    library("path");
    final NativeLibraryLocator locator = locator(Map.of(
        NativeLibraryLocator.LIBRARY_DIR_VARIABLE, dir.resolve("empty").toString(),
        NativeLibraryLocator.INSTALL_DIR_VARIABLE, dir.resolve("install").toString()),
        dir.resolve("path").toString());
    assertEquals(Optional.of(installed), locator.locate(null));
  }

  @Test
  void locateFindsNothingWhenNoCandidateExists() throws IOException {
    library("elsewhere");
    final NativeLibraryLocator locator = locator(
        Map.of(NativeLibraryLocator.LIBRARY_DIR_VARIABLE, dir.resolve("empty").toString()),
        dir.resolve("missing").toString());
    assertEquals(Optional.empty(), locator.locate(null));
    assertEquals(Optional.empty(), locator.locate(dir.resolve("bogus")));
  }

  @Test
  void aDirectoryIsNotTheLibrary() throws IOException {
    Files.createDirectories(dir.resolve("lib").resolve(FILE));
    assertEquals(Optional.empty(), locator(Map.of(), null).locate(dir.resolve("lib")));
  }

  @ParameterizedTest
  @CsvSource({"amd64, intel64", "x86_64, intel64", "aarch64, aarch64", "arm64, arm64",
      "riscv64, riscv64"})
  void architecturesMapToArchiveDirectories(final String architecture, final String expected) {
    assertEquals(expected, NativeLibraryLocator.architectureDirectory(architecture));
  }

  @Test
  void theSystemLocatorUsesThePlatformFileName() {
    assertEquals(System.mapLibraryName(NativeLibraryLocator.C_LIBRARY),
        NativeLibraryLocator.system().fileName());
  }
}
