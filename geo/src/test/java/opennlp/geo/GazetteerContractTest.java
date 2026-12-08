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
package opennlp.geo;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Pins the argument checks and the shared contract corners of every gazetteer of this module,
 * over the fixture of {@link GazetteerFoldingRuleTest}: the exact failure messages, the region
 * code validation, and the immutability and source scoping of the answers.
 */
public class GazetteerContractTest {

  private static final String GAZETTEERS = "opennlp.geo.GazetteerFoldingRuleTest#gazetteers";

  static Stream<Arguments> nullArguments() throws IOException {
    return GazetteerFoldingRuleTest.gazetteers().flatMap(g -> {
      final Gazetteer gazetteer = (Gazetteer) g.get()[1];
      return Stream.of(
          Arguments.of(g.get()[0], (Executable) () -> gazetteer.lookup(null),
              "name must not be null"),
          Arguments.of(g.get()[0], (Executable) () -> gazetteer.byId(null, "ny"),
              "source must not be null"),
          Arguments.of(g.get()[0], (Executable) () -> gazetteer.byId("fixture", null),
              "recordId must not be null"),
          Arguments.of(g.get()[0], (Executable) () -> gazetteer.byRegion(null),
              "isoCountryCode must not be null"));
    });
  }

  @ParameterizedTest(name = "{0}: {2}")
  @MethodSource("nullArguments")
  void testRejectsANullArgumentByName(String kind, Executable call, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, call).getMessage(), kind);
  }

  static Stream<Arguments> gazetteersAndMalformedRegionCodes() throws IOException {
    final List<String> malformed = List.of("", "U", "USA", "U1", "ÜS", "ＵＳ");
    return GazetteerFoldingRuleTest.gazetteers().flatMap(g -> malformed.stream()
        .map(code -> Arguments.of(g.get()[0], g.get()[1], code)));
  }

  /** A region code is two ASCII letters; an umlaut or fullwidth letters are not ISO 3166-1. */
  @ParameterizedTest(name = "{0}: \"{2}\"")
  @MethodSource("gazetteersAndMalformedRegionCodes")
  void testRejectsAMalformedRegionCode(String kind, Gazetteer gazetteer, String code) {
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> gazetteer.byRegion(code));
    assertEquals("isoCountryCode must be an ISO 3166-1 alpha-2 code (two ASCII letters), got: "
        + code, e.getMessage(), kind);
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(GAZETTEERS)
  void testRegionCodesMatchInEitherCase(String kind, Gazetteer gazetteer) throws IOException {
    assertEquals(gazetteer.byRegion("US"), gazetteer.byRegion("us"), kind);
    assertTrue(gazetteer.byRegion("US").isPresent(), kind);
    assertTrue(gazetteer.byRegion("ZZ").isEmpty(), kind);
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource(GAZETTEERS)
  void testAnswersAreImmutableAndScopedToTheSources(String kind, Gazetteer gazetteer)
      throws IOException {
    final List<GazetteerEntry> found = gazetteer.lookup("New York");
    assertThrows(UnsupportedOperationException.class, () -> found.add(found.get(0)), kind);
    for (final GazetteerEntry entry : found) {
      assertTrue(gazetteer.sources().contains(entry.source()), kind);
      assertEquals(entry, gazetteer.byId(entry.source(), entry.recordId()).orElseThrow(), kind);
    }
    assertTrue(gazetteer.byId("unknown-source", "ny").isEmpty(), kind);
  }

  static Stream<Arguments> loaderArguments() {
    final InputStream empty = new ByteArrayInputStream(new byte[0]);
    return Stream.of(
        Arguments.of("GeoNamesGazetteer.load(InputStream)",
            (Executable) () -> GeoNamesGazetteer.load((InputStream) null), "in must not be null"),
        Arguments.of("GeoNamesGazetteer.load(Path)",
            (Executable) () -> GeoNamesGazetteer.load((Path) null), "table must not be null"),
        Arguments.of("OvertureGazetteer.load(InputStream)",
            (Executable) () -> OvertureGazetteer.load((InputStream) null), "in must not be null"),
        Arguments.of("OvertureGazetteer.load(Path)",
            (Executable) () -> OvertureGazetteer.load((Path) null), "table must not be null"),
        Arguments.of("UserGazetteer.load(InputStream, null)",
            (Executable) () -> UserGazetteer.load((InputStream) null, "customer"),
            "in must not be null"),
        Arguments.of("UserGazetteer.load(in, blank source)",
            (Executable) () -> UserGazetteer.load(empty, "　"),
            "source must not be null or blank"),
        Arguments.of("UserGazetteer.load(Path, null source)",
            (Executable) () -> UserGazetteer.load(Path.of("customer.tsv"), null),
            "source must not be null or blank"),
        Arguments.of("UserGazetteer.loadSuppressions(InputStream)",
            (Executable) () -> UserGazetteer.loadSuppressions((InputStream) null),
            "in must not be null"),
        Arguments.of("UserGazetteer.loadSuppressions(Path)",
            (Executable) () -> UserGazetteer.loadSuppressions((Path) null),
            "table must not be null"),
        Arguments.of("InMemoryGazetteer.fromEntries(null)",
            (Executable) () -> InMemoryGazetteer.fromEntries(null), "entries must not be null"),
        Arguments.of("InMemoryGazetteer.fromEntries([null])",
            (Executable) () -> InMemoryGazetteer.fromEntries(Arrays.asList((GazetteerEntry) null)),
            "entries must not contain a null element"));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("loaderArguments")
  void testLoadersRejectInvalidArguments(String call, Executable load, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, load).getMessage(), call);
  }

}
