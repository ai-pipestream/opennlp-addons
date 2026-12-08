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
package opennlp.embeddings;

import java.io.IOException;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import opennlp.embeddings.spi.TeacherEncoder;
import opennlp.embeddings.spi.TeacherEncoderProvider;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

/**
 * A teacher encoder provider for distillation tests that run no ONNX Runtime. A test installs a
 * {@link TeacherEncoder} for a teacher directory with {@link #install(Path, TeacherEncoder)},
 * which writes a placeholder {@code onnx/model.onnx}, and hands the lookup that
 * {@link #providers(Path)} builds to {@link ModelDistiller}. That lookup finds this provider
 * through a service file in a scratch directory, the way an application finds its own provider
 * with its own class loader; the default lookup of the module stays empty.
 */
public final class FakeTeacherEncoderProvider implements TeacherEncoderProvider {

  /** The name of this provider. */
  static final String NAME = "fake-teacher";

  /** The installed encoders, by the absolute, normalized path of their placeholder graph. */
  private static final Map<Path, TeacherEncoder> ENCODERS = new ConcurrentHashMap<>();

  /** Creates the provider; the service loader calls this. */
  public FakeTeacherEncoderProvider() {
  }

  /**
   * Installs an encoder for a teacher directory: writes a placeholder {@code onnx/model.onnx}
   * and makes {@link #create(ProviderSpec)} return {@code encoder} for it.
   *
   * @param teacherDirectory The teacher directory; created when missing.
   * @param encoder          The encoder the distillation runs.
   * @return The placeholder graph file.
   * @throws IOException Thrown if the placeholder cannot be written.
   */
  static Path install(Path teacherDirectory, TeacherEncoder encoder) throws IOException {
    final Path graph = teacherDirectory.resolve(ModelFileNames.ONNX_MODEL);
    Files.createDirectories(graph.getParent());
    Files.writeString(graph, "a placeholder; the test installed the encoder for this path");
    ENCODERS.put(key(graph), encoder);
    return graph;
  }

  /**
   * Builds a provider lookup that contains this provider only, through a class loader that
   * serves a service file written into {@code scratchDirectory}.
   *
   * @param scratchDirectory An empty directory for the service file.
   * @return The lookup.
   * @throws IOException Thrown if the service file cannot be written.
   */
  static Providers<TeacherEncoderProvider> providers(Path scratchDirectory) throws IOException {
    try (URLClassLoader loader = serviceClassLoader(scratchDirectory)) {
      return Providers.of(TeacherEncoderProvider.class, loader);
    }
  }

  /**
   * Builds a class loader that serves a service file naming this provider, the way an
   * application's own class loader serves the service file of its provider's jar.
   *
   * @param scratchDirectory An empty directory for the service file.
   * @return The class loader; the caller closes it.
   * @throws IOException Thrown if the service file cannot be written.
   */
  static URLClassLoader serviceClassLoader(Path scratchDirectory) throws IOException {
    final Path services = scratchDirectory.resolve("META-INF").resolve("services")
        .resolve(TeacherEncoderProvider.class.getName());
    Files.createDirectories(services.getParent());
    Files.writeString(services, FakeTeacherEncoderProvider.class.getName() + "\n");
    return new URLClassLoader(new URL[] {scratchDirectory.toUri().toURL()},
        FakeTeacherEncoderProvider.class.getClassLoader());
  }

  /** {@inheritDoc} */
  @Override
  public String name() {
    return NAME;
  }

  /** {@inheritDoc} */
  @Override
  public boolean supports(ProviderSpec spec) {
    ParamChecks.requireNonNullArg(spec, "spec");
    return spec.path().map(path -> ENCODERS.containsKey(key(path))).orElse(false);
  }

  /** {@inheritDoc} */
  @Override
  public TeacherEncoder create(ProviderSpec spec) {
    if (!supports(spec)) {
      throw new IllegalArgumentException("spec is not supported: " + spec);
    }
    return ENCODERS.get(key(spec.path().orElseThrow()));
  }

  /**
   * {@return the registry key of a graph path}
   *
   * @param graph The graph path.
   */
  private static Path key(Path graph) {
    return graph.toAbsolutePath().normalize();
  }
}
