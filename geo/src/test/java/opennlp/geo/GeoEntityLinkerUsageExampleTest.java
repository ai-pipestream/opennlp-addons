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

import java.io.IOException;
import java.util.List;

import org.junit.jupiter.api.Test;

import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks the entity linker listings of the {@code geo.xml} manual chapter against the
 * bundled gazetteer: the other mentions and the region name of a sentence move Springfield
 * to Illinois, a region name next to the mention moves London to Ontario, and weights that
 * keep only the population prior pick the largest Springfield again.
 */
public class GeoEntityLinkerUsageExampleTest {

  /** The example sentence: an ambiguous Springfield among two Illinois cities. */
  private static final String TEXT =
      "Officials met in Springfield, Illinois after stops in Decatur and Chicago.";

  /** The location mentions a name finder would find: Springfield, Decatur, Chicago. */
  private static final List<Span> MENTIONS =
      List.of(new Span(17, 28), new Span(54, 61), new Span(66, 73));

  private final Gazetteer gazetteer = BundledGazetteer.getInstance();

  /** The linker of the listing, which keeps three candidates per mention. */
  private final GeoEntityLinker linker =
      GeoEntityLinker.builder(gazetteer).maxCandidates(3).build();

  @Test
  void testExampleSpansCoverTheMentions() {
    assertEquals(List.of("Springfield", "Decatur", "Chicago"), MENTIONS.stream()
        .map(span -> span.getCoveredText(TEXT).toString()).toList());
  }

  /**
   * The bundled table has Springfields in Massachusetts, Missouri, Illinois, Ohio and
   * Oregon. The population prior alone picks Massachusetts; the linker picks Illinois,
   * which lies next to Decatur and Chicago and is named in the sentence.
   */
  @Test
  void testContextPicksSpringfieldIllinois() throws IOException {
    final List<GeoResolution> resolutions = linker.resolve(TEXT, MENTIONS);
    assertEquals(3, resolutions.size());
    assertEquals(List.of("Illinois"), resolutions.get(0).entry().containment());
    assertEquals(resolutions.get(0).confidence(),
        linker.link(TEXT, MENTIONS).get(0).get(0).score());
    assertEquals(List.of("Massachusetts"), new PopulationPriorGeocoder(gazetteer)
        .resolve(TEXT, MENTIONS).get(0).entry().containment());

    final List<LinkedCandidate> springfield = linker.link(TEXT, MENTIONS).get(0);
    assertEquals(List.of("Illinois", "Ohio", "Massachusetts"), springfield.stream()
        .map(candidate -> candidate.entry().containment().get(0)).toList());
    final LinkedCandidate illinois = springfield.get(0);
    final LinkedCandidate massachusetts = springfield.get(2);
    assertEquals(1.0, illinois.fuzzyScore());
    assertTrue(illinois.geohashScore() > massachusetts.geohashScore());
    assertTrue(illinois.provinceScore() > massachusetts.provinceScore());
    assertEquals(1.0, massachusetts.populationScore());
    assertTrue(illinois.populationScore() < massachusetts.populationScore());
  }

  /**
   * A lone mention has no other mentions to lean on; the region name next to it moves
   * London from England to Ontario.
   */
  @Test
  void testRegionNameMovesLondonToOntario() throws IOException {
    final String text = "The Thames runs through London, Ontario.";
    assertEquals("London", new Span(24, 30).getCoveredText(text).toString());
    final List<GeoResolution> london = linker.resolve(text, List.of(new Span(24, 30)));
    assertEquals("CA", london.get(0).entry().countryCode());
    assertEquals(List.of("Ontario"), london.get(0).entry().containment());
  }

  /**
   * Weights that keep only the population prior pick the largest Springfield, as the
   * population prior geocoder does.
   */
  @Test
  void testPopulationOnlyWeights() throws IOException {
    final GeoEntityLinker prior = GeoEntityLinker.builder(gazetteer)
        .weights(new LinkerWeights(0, 0, 0, 0, 1))
        .build();
    assertEquals(List.of("Massachusetts"),
        prior.resolve(TEXT, MENTIONS).get(0).entry().containment());
  }
}
