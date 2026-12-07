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
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.function.UnaryOperator;

import opennlp.tools.util.StringUtil;

/**
 * Finds the OpenVINO C library file without loading it. The candidates, in order:
 * <ol>
 *   <li>the directory of the {@code libraryDir} option, if it is set: then no other directory is
 *       searched;</li>
 *   <li>the directory named by the environment variable {@value #LIBRARY_DIR_VARIABLE};</li>
 *   <li>{@code runtime/lib/<arch>} below the directory named by the environment variable
 *       {@value #INSTALL_DIR_VARIABLE}, which the OpenVINO {@code setupvars} script sets, where
 *       {@code <arch>} is {@code intel64} on x86-64 and the JVM architecture name otherwise;</li>
 *   <li>the directories of the {@code java.library.path} system property, which on Linux include
 *       those of {@code LD_LIBRARY_PATH}.</li>
 * </ol>
 * The first candidate that is a regular file wins. Instances are immutable and thread-safe.
 */
final class NativeLibraryLocator {

  /** The environment variable that names the directory of the OpenVINO libraries. */
  static final String LIBRARY_DIR_VARIABLE = "OPENVINO_LIB_DIR";

  /** The environment variable that names the OpenVINO installation directory. */
  static final String INSTALL_DIR_VARIABLE = "INTEL_OPENVINO_DIR";

  /** The base name of the OpenVINO C library, mapped to a file name by the platform. */
  static final String C_LIBRARY = "openvino_c";

  private static final String RUNTIME_DIR = "runtime";
  private static final String LIB_DIR = "lib";
  private static final String X86_64_DIR = "intel64";

  private final UnaryOperator<String> environment;
  private final String libraryPath;
  private final String architecture;
  private final String fileName;

  /**
   * @param environment Answers an environment variable with its value or {@code null}.
   * @param libraryPath The value of {@code java.library.path}, or {@code null}.
   * @param architecture The value of {@code os.arch}.
   * @param fileName The file name of the library, such as {@code libopenvino_c.so}.
   */
  NativeLibraryLocator(final UnaryOperator<String> environment, final String libraryPath,
      final String architecture, final String fileName) {
    this.environment = environment;
    this.libraryPath = libraryPath;
    this.architecture = architecture;
    this.fileName = fileName;
  }

  /**
   * {@return a locator for the running process}
   */
  static NativeLibraryLocator system() {
    return new NativeLibraryLocator(System::getenv, System.getProperty("java.library.path"),
        System.getProperty("os.arch"), System.mapLibraryName(C_LIBRARY));
  }

  /**
   * {@return the file name of the library, such as {@code libopenvino_c.so}}
   */
  String fileName() {
    return fileName;
  }

  /**
   * Lists the candidate files in search order. Entries that are not valid paths are left out,
   * since they cannot name the library.
   *
   * @param libraryDir The directory of the {@code libraryDir} option, or {@code null} if the
   *     option is not set.
   * @return The candidate files. Unmodifiable and never {@code null}.
   */
  List<Path> candidates(final Path libraryDir) {
    final List<Path> candidates = new ArrayList<>();
    if (libraryDir != null) {
      candidates.add(libraryDir.resolve(fileName));
      return Collections.unmodifiableList(candidates);
    }
    addCandidate(candidates, environment.apply(LIBRARY_DIR_VARIABLE));
    final String installDir = environment.apply(INSTALL_DIR_VARIABLE);
    if (installDir != null && !StringUtil.isUnicodeBlank(installDir)) {
      addCandidate(candidates, installDir + File.separatorChar + RUNTIME_DIR + File.separatorChar
          + LIB_DIR + File.separatorChar + architectureDirectory(architecture));
    }
    if (libraryPath != null) {
      for (final String directory : StringUtil.split(libraryPath, File.pathSeparatorChar)) {
        addCandidate(candidates, directory);
      }
    }
    return Collections.unmodifiableList(candidates);
  }

  /**
   * Finds the library file.
   *
   * @param libraryDir The directory of the {@code libraryDir} option, or {@code null} if the
   *     option is not set.
   * @return The first candidate of {@link #candidates(Path)} that is a regular file, or
   *     {@link Optional#empty()} if there is none.
   */
  Optional<Path> locate(final Path libraryDir) {
    for (final Path candidate : candidates(libraryDir)) {
      if (Files.isRegularFile(candidate)) {
        return Optional.of(candidate);
      }
    }
    return Optional.empty();
  }

  /**
   * Maps a JVM architecture name to the directory name of an OpenVINO archive.
   *
   * @param architecture The value of {@code os.arch}.
   * @return {@code intel64} for x86-64, otherwise {@code architecture} itself.
   */
  static String architectureDirectory(final String architecture) {
    return "amd64".equals(architecture) || "x86_64".equals(architecture)
        ? X86_64_DIR : architecture;
  }

  /**
   * Adds the library file in a directory to the candidates, unless the directory is blank or not
   * a valid path.
   *
   * @param candidates The candidates to add to.
   * @param directory The directory, or {@code null}.
   */
  private void addCandidate(final List<Path> candidates, final String directory) {
    if (directory == null || StringUtil.isUnicodeBlank(directory)) {
      return;
    }
    try {
      candidates.add(Path.of(directory).resolve(fileName));
    } catch (final InvalidPathException ignore) {
      // A directory that is not a valid path cannot hold the library, so it is not a candidate.
    }
  }
}
