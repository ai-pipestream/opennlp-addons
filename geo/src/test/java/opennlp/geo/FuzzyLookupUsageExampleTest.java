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
import java.util.Map;

import org.junit.jupiter.api.Test;

import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.geo.GeoPoint;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the fuzzy lookup listings of the {@code geo.xml} manual chapter: a misspelled
 * London in the bundled gazetteer, and a misspelled Moscow in Cyrillic.
 */
public class FuzzyLookupUsageExampleTest {

  /**
   * {@code Londn} is one deletion away from the three Londons of the bundled table, which
   * all score 0.9 and come by population: England, Ontario, Kentucky.
   */
  @Test
  void testMisspelledLondon() throws IOException {
    final Gazetteer gazetteer = BundledGazetteer.getInstance();
    final List<GazetteerMatch> matches =
        gazetteer.lookupFuzzy("Londn", FuzzyMetric.COMBINED, 0.8, 3);

    assertEquals(List.of("GB", "CA", "US"),
        matches.stream().map(match -> match.entry().countryCode()).toList());
    for (final GazetteerMatch match : matches) {
      assertEquals("London", match.entry().name());
      assertEquals(0.9, match.similarity(), 1e-12);
    }
  }

  /**
   * One wrong vowel in six Cyrillic letters leaves a normalized Levenshtein similarity
   * of 5/6.
   */
  @Test
  void testMisspelledMoscowInCyrillic() throws IOException {
    final Gazetteer gazetteer = InMemoryGazetteer.fromEntries(List.of(
        new GazetteerEntry("crm", "msk", "Москва", List.of("Moscow"),
            new GeoPoint(55.7558, 37.6173), "RU", List.of(), 12_600_000L,
            GazetteerEntry.FEATURE_CLASS_CITY, Map.of())));
    final List<GazetteerMatch> matches =
        gazetteer.lookupFuzzy("Масква", FuzzyMetric.NORMALIZED_LEVENSHTEIN, 0.8, 5);

    assertEquals("msk", matches.get(0).entry().recordId());
    assertEquals(5.0 / 6.0, matches.get(0).similarity(), 1e-12);
  }
}
