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
import java.net.URISyntaxException;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.PathMatcher;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Keeps the reachability metadata of this add-on in step with the OpenNLP jars it covers: the
 * shipped file must be the one {@link ReachabilityMetadataGenerator} writes for them, and every
 * non-class file under {@code opennlp/} in those jars must be covered by a resource glob, or a
 * native image cannot read it.
 */
public class ReachabilityMetadataTest {

  private static final String METADATA = ReachabilityMetadataGenerator.METADATA;

  private static final String CLASS_SUFFIX = ".class";

  private static ShippedMetadata shipped;

  private static List<PathMatcher> globs;

  @BeforeAll
  static void readGlobs() throws IOException {
    shipped = ShippedMetadata.load();
    globs = new ArrayList<>();
    for (String glob : shipped.globs()) {
      globs.add(matcher(glob));
    }
    assertFalse(globs.isEmpty(), "no resource globs in " + METADATA);
  }

  /**
   * @param glob A resource glob of the metadata.
   * @return A matcher for the relative resource paths the glob covers.
   */
  private static PathMatcher matcher(String glob) {
    return FileSystems.getDefault().getPathMatcher("glob:" + glob);
  }

  static Stream<String> bundledResources() throws IOException, URISyntaxException {
    final List<String> resources = new ArrayList<>();
    for (Path location : ReachabilityMetadataGenerator.scannedJars()) {
      if (Files.isDirectory(location)) {
        resources.addAll(resourcesUnder(location));
      } else {
        try (FileSystem jar = FileSystems.newFileSystem(location, Map.of())) {
          resources.addAll(resourcesUnder(jar.getPath("/")));
        }
      }
    }
    return resources.stream();
  }

  private static List<String> resourcesUnder(Path root) throws IOException {
    final Path opennlp = root.resolve("opennlp");
    if (!Files.isDirectory(opennlp)) {
      return List.of();
    }
    try (Stream<Path> files = Files.walk(opennlp)) {
      return files.filter(Files::isRegularFile)
          .map(p -> root.relativize(p).toString())
          .filter(name -> !name.endsWith(CLASS_SUFFIX))
          .toList();
    }
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("bundledResources")
  void testResourceIsCoveredByMetadata(String resource) {
    final Path path = Path.of(resource);
    assertTrue(globs.stream().anyMatch(g -> g.matches(path)),
        resource + " is not covered by a resource glob in " + METADATA);
  }

  static Stream<String> shippedGlobs() {
    return shipped.globs().stream();
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("shippedGlobs")
  void testEveryGlobMatchesABundledResource(String glob) throws IOException, URISyntaxException {
    final PathMatcher matcher = matcher(glob);
    assertTrue(bundledResources().map(Path::of).anyMatch(matcher::matches),
        glob + " matches no resource of the OpenNLP jars");
  }

  @Test
  void testShippedMetadataMatchesTheCoreJars() throws IOException, URISyntaxException {
    assertEquals(ReachabilityMetadataGenerator.generate(), shipped.json(),
        "the metadata is out of date; run ReachabilityMetadataGenerator.main");
  }

  @Test
  void testMetadataDoesNotClaimClasses() {
    final Path classFile = Path.of("opennlp", "tools", "util", "Version.class");
    assertFalse(globs.stream().anyMatch(g -> g.matches(classFile)),
        "resource globs must not match class files");
  }
}
