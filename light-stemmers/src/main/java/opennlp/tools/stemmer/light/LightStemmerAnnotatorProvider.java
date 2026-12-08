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
import java.util.function.Function;
import java.util.function.Supplier;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotatorProvider;
import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.stemmer.StemmerAnnotator;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.ext.ProviderSpec;

/**
 * Provides a {@link StemmerAnnotator} over a light or minimal stemmer under the name
 * {@value #NAME}, so a pipeline configuration can choose one by name.
 *
 * <p>A supported spec has no location, names the stemmer in the {@value #ALGORITHM_OPTION}
 * option, and has no other option except {@value #VARIETY_OPTION} for the Norwegian
 * stemmers. The algorithm names are {@code english-minimal}, {@code finnish-light},
 * {@code french-light}, {@code french-minimal}, {@code german-light},
 * {@code german-minimal}, {@code hungarian-light}, {@code italian-light},
 * {@code norwegian-light}, {@code norwegian-minimal}, {@code portuguese-light},
 * {@code russian-light}, {@code spanish-light}, {@code spanish-minimal},
 * {@code swedish-light} and {@code swedish-minimal}. The variety is {@code bokmaal}, the
 * default, {@code nynorsk} or {@code both}. Values are compared ignoring case.</p>
 *
 * <p>The names do not overlap the Snowball algorithm names of the core {@code stemmer}
 * provider, so both providers can be installed together. Each created annotator stems
 * with its own stemmer, which lower-cases each token and composes it to NFC first, so tokens
 * need no preparation.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class LightStemmerAnnotatorProvider implements DocumentAnnotatorProvider {

  /** The name of this provider. */
  public static final String NAME = "light-stemmer";

  /** The option that names the stemmer. */
  public static final String ALGORITHM_OPTION = "algorithm";

  /** The option that names the written standards of the Norwegian stemmers. */
  public static final String VARIETY_OPTION = "variety";

  /** The {@value #VARIETY_OPTION} value for both Norwegian written standards. */
  private static final String BOTH = "both";

  /** The Norwegian stemmers by algorithm name, created per selected standards. */
  private static final Map<String, Function<NorwegianVariety[], Stemmer>> NORWEGIAN = Map.of(
      "norwegian-light",
      varieties -> new NorwegianLightStemmer(varieties[0], varieties),
      "norwegian-minimal",
      varieties -> new NorwegianMinimalStemmer(varieties[0], varieties));

  /** The other stemmers by algorithm name. */
  private static final Map<String, Supplier<Stemmer>> STEMMERS = Map.ofEntries(
      Map.entry("english-minimal", () -> new EnglishMinimalStemmer()),
      Map.entry("finnish-light", () -> new FinnishLightStemmer()),
      Map.entry("french-light", () -> new FrenchLightStemmer()),
      Map.entry("french-minimal", () -> new FrenchMinimalStemmer()),
      Map.entry("german-light", () -> new GermanLightStemmer()),
      Map.entry("german-minimal", () -> new GermanMinimalStemmer()),
      Map.entry("hungarian-light", () -> new HungarianLightStemmer()),
      Map.entry("italian-light", () -> new ItalianLightStemmer()),
      Map.entry("portuguese-light", () -> new PortugueseLightStemmer()),
      Map.entry("russian-light", () -> new RussianLightStemmer()),
      Map.entry("spanish-light", () -> new SpanishLightStemmer()),
      Map.entry("spanish-minimal", () -> new SpanishMinimalStemmer()),
      Map.entry("swedish-light", () -> new SwedishLightStemmer()),
      Map.entry("swedish-minimal", () -> new SwedishMinimalStemmer()));

  /** {@inheritDoc} */
  @Override
  public String name() {
    return NAME;
  }

  /** {@inheritDoc} */
  @Override
  public boolean supports(ProviderSpec spec) {
    ParamChecks.requireNonNullArg(spec, "spec");
    return stemmer(spec) != null;
  }

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code spec} is {@code null} or not
   *         supported.
   */
  @Override
  public DocumentAnnotator create(ProviderSpec spec) {
    ParamChecks.requireNonNullArg(spec, "spec");
    final Stemmer stemmer = stemmer(spec);
    if (stemmer == null) {
      throw new IllegalArgumentException("Unsupported spec: " + spec);
    }
    return new StemmerAnnotator(stemmer);
  }

  /**
   * Creates the stemmer a spec names.
   *
   * @param spec The spec.
   * @return A new stemmer, or {@code null} if the spec is not supported.
   */
  private Stemmer stemmer(ProviderSpec spec) {
    if (spec.location().isPresent()) {
      return null;
    }
    final String algorithm = spec.option(ALGORITHM_OPTION, null);
    if (algorithm == null) {
      return null;
    }
    final String key = StringUtil.toLowerCase(algorithm);
    final Function<NorwegianVariety[], Stemmer> norwegian = NORWEGIAN.get(key);
    if (norwegian != null) {
      if (!spec.hasOnlyOptions(ALGORITHM_OPTION, VARIETY_OPTION)) {
        return null;
      }
      final NorwegianVariety[] varieties =
          varieties(spec.option(VARIETY_OPTION, NorwegianVariety.BOKMAAL.name()));
      return varieties == null ? null : norwegian.apply(varieties);
    }
    final Supplier<Stemmer> stemmer = STEMMERS.get(key);
    return stemmer == null || !spec.hasOnlyOptions(ALGORITHM_OPTION) ? null : stemmer.get();
  }

  /**
   * Reads the Norwegian written standards an option value names.
   *
   * @param variety The option value.
   * @return The standards, or {@code null} for an unknown value.
   */
  private NorwegianVariety[] varieties(String variety) {
    final String key = StringUtil.toLowerCase(variety);
    if (BOTH.equals(key)) {
      return NorwegianVariety.values();
    }
    for (final NorwegianVariety candidate : NorwegianVariety.values()) {
      if (StringUtil.toLowerCase(candidate.name()).equals(key)) {
        return new NorwegianVariety[] {candidate};
      }
    }
    return null;
  }
}
