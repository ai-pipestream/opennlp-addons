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
package opennlp.tools.stemmer.light;

import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.params.provider.Arguments;

import opennlp.tools.stemmer.Stemmer;

/**
 * The stemmer configurations the tests share, by the name of their vocabulary fixture: the
 * language code, {@code light} or {@code minimal}, and for Norwegian the written standard.
 */
final class LightStemmerFixtures {

  /** Every stemmer configuration under test, by fixture name. */
  static final Map<String, Stemmer> STEMMERS = Map.ofEntries(
      Map.entry("de-light", new GermanLightStemmer()),
      Map.entry("de-minimal", new GermanMinimalStemmer()),
      Map.entry("en-minimal", new EnglishMinimalStemmer()),
      Map.entry("es-light", new SpanishLightStemmer()),
      Map.entry("es-minimal", new SpanishMinimalStemmer()),
      Map.entry("fi-light", new FinnishLightStemmer()),
      Map.entry("fr-light", new FrenchLightStemmer()),
      Map.entry("fr-minimal", new FrenchMinimalStemmer()),
      Map.entry("hu-light", new HungarianLightStemmer()),
      Map.entry("it-light", new ItalianLightStemmer()),
      Map.entry("no-light-bokmaal", new NorwegianLightStemmer(NorwegianVariety.BOKMAAL)),
      Map.entry("no-light-nynorsk", new NorwegianLightStemmer(NorwegianVariety.NYNORSK)),
      Map.entry("no-minimal-bokmaal", new NorwegianMinimalStemmer(NorwegianVariety.BOKMAAL)),
      Map.entry("no-minimal-nynorsk", new NorwegianMinimalStemmer(NorwegianVariety.NYNORSK)),
      Map.entry("pt-light", new PortugueseLightStemmer()),
      Map.entry("ru-light", new RussianLightStemmer()),
      Map.entry("sv-light", new SwedishLightStemmer()),
      Map.entry("sv-minimal", new SwedishMinimalStemmer()));

  private LightStemmerFixtures() {
  }

  /**
   * {@return the fixture name and stemmer of every configuration, sorted by name}
   */
  static Stream<Arguments> stemmers() {
    return STEMMERS.entrySet().stream().sorted(Map.Entry.comparingByKey())
        .map(e -> Arguments.of(e.getKey(), e.getValue()));
  }
}
