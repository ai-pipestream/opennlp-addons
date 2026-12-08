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
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.geo.Geocoder;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * A {@link Geocoder} that ranks each mention's candidates by five scores, so that the
 * place the rest of the document points to wins over a larger namesake:
 *
 * <ul>
 *   <li>Name similarity: candidates come from
 *   {@link Gazetteer#lookupFuzzy(CharSequence, FuzzyMetric, double, int)}, so a misspelled
 *   mention still finds its place when the gazetteer searches near names.</li>
 *   <li>Spatial closeness: a candidate near the candidates of the document's other mentions
 *   scores high, by shared Geohash prefix and by great-circle distance.</li>
 *   <li>Country evidence: English country names and flag emoji in the text, and the
 *   countries of other mentions' candidates, weighted by their distance to the mention.</li>
 *   <li>Region evidence: the names of the regions that contain a candidate, found in the
 *   text or among other mentions' candidates, weighted the same way.</li>
 *   <li>Population: the candidate's log population relative to the most populous candidate
 *   of the mention.</li>
 * </ul>
 *
 * <p>{@link LinkerWeights} combines the scores into one in {@code [0, 1]}; ties go to the
 * population prior. A context score without evidence is 0.5, so a lone mention keeps the
 * population favorite. Mentions with the same folded name are no evidence for each other,
 * neither through their candidates nor as a country or region name in the text, and neither
 * are mentions with the same several candidates, so a repeated or misspelled name cannot
 * confirm itself.</p>
 *
 * <p>Country and region names are matched over the words of the text as the gazetteers fold
 * them, so a name before the English possessive {@code 's} or a hyphen counts, and region
 * names of scripts written without spaces are found. A name inside a longer location mention,
 * as {@code Mexico} in {@code New Mexico}, belongs to that mention and is no evidence. The gap
 * between a mention and its evidence is counted in code points.</p>
 *
 * <p>{@link #resolve(CharSequence, List)} returns each mention's best candidate with its
 * combined score as the confidence; {@link #link(CharSequence, List)} returns the ranked
 * candidates with every score. Instances are immutable and thread-safe when the supplied
 * {@link Gazetteer} is.</p>
 *
 * @since 3.0.0
 */
public final class GeoEntityLinker implements Geocoder {

  /** The default lowest name similarity of a candidate. */
  public static final double DEFAULT_MIN_SIMILARITY = 0.8;

  /** The default Geohash length, cells about 40 km wide. */
  public static final int DEFAULT_GEOHASH_PRECISION = 4;

  /** The default gap, in code points, at which country and region evidence weight drops to 0.5. */
  public static final double DEFAULT_DECAY = 250.0;

  /** The default number of ranked candidates per mention. */
  public static final int DEFAULT_MAX_CANDIDATES = 5;

  /** The fewest candidates retrieved per mention, so context comes from more than the cap. */
  private static final int MIN_RETRIEVAL = 25;

  /** The weight of a country or region named by another mention's best candidate. */
  private static final double CANDIDATE_SIGNAL_WEIGHT = 0.5;

  /** The candidate set number of a mention with fewer than two candidates. */
  private static final int NO_CANDIDATE_SET = -1;

  private final Gazetteer gazetteer;
  private final FuzzyMetric metric;
  private final double minSimilarity;
  private final LinkerWeights weights;
  private final GeohashScorer geohash;
  private final CountryProximity country;
  private final ProvinceProximity province;
  private final int maxCandidates;

  /**
   * Initializes the linker with the default settings.
   *
   * @param gazetteer The gazetteer to resolve against. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code gazetteer} is {@code null}.
   */
  public GeoEntityLinker(Gazetteer gazetteer) {
    this(builder(gazetteer));
  }

  /**
   * Initializes the linker from a builder.
   *
   * @param builder The settings.
   */
  private GeoEntityLinker(Builder builder) {
    this.gazetteer = builder.gazetteer;
    this.metric = builder.metric;
    this.minSimilarity = builder.minSimilarity;
    this.weights = builder.weights;
    this.geohash = new GeohashScorer(builder.geohashPrecision);
    this.country = new CountryProximity(builder.countryDecay);
    this.province = new ProvinceProximity(builder.provinceDecay);
    this.maxCandidates = builder.maxCandidates;
  }

  /**
   * Starts a builder with the default settings.
   *
   * @param gazetteer The gazetteer to resolve against. Must not be {@code null}.
   * @return A new builder.
   * @throws IllegalArgumentException Thrown if {@code gazetteer} is {@code null}.
   */
  public static Builder builder(Gazetteer gazetteer) {
    return new Builder(ParamChecks.requireNonNullArg(gazetteer, "gazetteer"));
  }

  /**
   * {@inheritDoc}
   *
   * <p>Each resolution has the mention's best candidate and its combined score.</p>
   */
  @Override
  public List<GeoResolution> resolve(CharSequence text, List<Span> locationMentions)
      throws IOException {
    final List<List<LinkedCandidate>> linked = link(text, locationMentions);
    final List<GeoResolution> resolutions = new ArrayList<>(linked.size());
    for (int m = 0; m < linked.size(); m++) {
      final Span mention = locationMentions.get(m);
      if (!linked.get(m).isEmpty() && mention.length() > 0) {
        final LinkedCandidate best = linked.get(m).get(0);
        resolutions.add(new GeoResolution(mention, best.entry(), best.score()));
      }
    }
    return resolutions;
  }

  /**
   * Ranks the candidates of every mention.
   *
   * @param text             The whole document text the spans index into. Must not be
   *                         {@code null}.
   * @param locationMentions The location mention spans. Must not be {@code null} or contain
   *                         {@code null} elements, and every span must lie within
   *                         {@code text}.
   * @return One list per mention, in mention order: its candidates, best first, at most the
   *     configured maximum, and empty when the gazetteer has none.
   * @throws IllegalArgumentException Thrown if {@code text} or {@code locationMentions} is
   *     {@code null}, or a mention is {@code null} or out of the text's bounds.
   * @throws IOException Thrown if the gazetteer fails with it.
   */
  public List<List<LinkedCandidate>> link(CharSequence text, List<Span> locationMentions)
      throws IOException {
    GeocoderInput.validateResolveArguments(text, locationMentions);
    final int count = locationMentions.size();
    if (count == 0) {
      return List.of();
    }
    final int retrieval = Math.max(maxCandidates, MIN_RETRIEVAL);
    final DocumentWords words = new DocumentWords(text, locationMentions);
    final Map<String, Integer> nameIdsByKey = new HashMap<>();
    final Map<String, List<GazetteerMatch>> hitsBySurface = new HashMap<>();
    final List<List<GazetteerMatch>> hits = new ArrayList<>(count);
    final List<List<List<String>>> regions = new ArrayList<>(count);
    final int[] nameIds = new int[count];
    final List<CountryProximity.Signal> countries = new ArrayList<>(country.textSignals(words));
    final List<ProvinceProximity.Signal> candidateRegions = new ArrayList<>();
    for (int m = 0; m < count; m++) {
      final Span mention = locationMentions.get(m);
      final String surface = mention.getCoveredText(text).toString();
      nameIds[m] = nameIdsByKey.computeIfAbsent(GazetteerIndex.foldKey(surface),
          unused -> nameIdsByKey.size());
      List<GazetteerMatch> found = hitsBySurface.get(surface);
      if (found == null) {
        found = gazetteer.lookupFuzzy(surface, metric, minSimilarity, retrieval);
        hitsBySurface.put(surface, found);
      }
      hits.add(found);
      final List<List<String>> foundRegions = new ArrayList<>(found.size());
      for (int c = 0; c < found.size(); c++) {
        final GazetteerEntry entry = found.get(c).entry();
        final List<String> containment = foldAll(entry.containment());
        foundRegions.add(containment);
        final double weight = CANDIDATE_SIGNAL_WEIGHT * found.get(c).similarity() / (1.0 + c);
        if (entry.countryCode() != null) {
          countries.add(new CountryProximity.Signal(mention, entry.countryCode(), weight));
        }
        for (final String region : containment) {
          candidateRegions.add(new ProvinceProximity.Signal(mention, region, weight));
        }
      }
      regions.add(foundRegions);
    }

    final double[][] geohashScores = geohash.scores(hits, nameIds);
    final int[] candidateSetIds = candidateSetIds(hits);
    final List<List<LinkedCandidate>> linked = new ArrayList<>(count);
    for (int m = 0; m < count; m++) {
      final List<GazetteerMatch> found = hits.get(m);
      if (found.isEmpty()) {
        linked.add(List.of());
        continue;
      }
      final Span mention = locationMentions.get(m);
      final List<Span> repeats = repeatsOf(m, locationMentions, nameIds, candidateSetIds);
      double maxLogPopulation = 0.0;
      for (final GazetteerMatch match : found) {
        maxLogPopulation = Math.max(maxLogPopulation, Math.log1p(match.entry().population()));
      }
      final List<LinkedCandidate> ranked = new ArrayList<>(found.size());
      for (int c = 0; c < found.size(); c++) {
        final GazetteerEntry entry = found.get(c).entry();
        final double fuzzyScore = found.get(c).similarity();
        final double countryScore =
            country.score(mention, repeats, entry.countryCode(), countries, words);
        final double provinceScore =
            province.score(mention, repeats, regions.get(m).get(c), candidateRegions, words);
        final double populationScore = maxLogPopulation <= 0.0 ? EvidenceTally.NEUTRAL
            : Math.clamp(Math.log1p(entry.population()) / maxLogPopulation, 0.0, 1.0);
        final double score = weights.combine(fuzzyScore, geohashScores[m][c], countryScore,
            provinceScore, populationScore);
        ranked.add(new LinkedCandidate(entry, score, fuzzyScore, geohashScores[m][c],
            countryScore, provinceScore, populationScore));
      }
      ranked.sort(Comparator.comparingDouble(LinkedCandidate::score).reversed()
          .thenComparing(LinkedCandidate::entry, CandidateRanking.BY_PRIOR));
      linked.add(List.copyOf(ranked.subList(0, Math.min(maxCandidates, ranked.size()))));
    }
    return linked;
  }

  /**
   * Folds region names, leaving out those without a word.
   *
   * @param names The names.
   * @return The folded names.
   */
  private List<String> foldAll(List<String> names) {
    final List<String> folded = new ArrayList<>(names.size());
    for (final String name : names) {
      final String key = GazetteerIndex.foldKey(name);
      if (!key.isEmpty()) {
        folded.add(key);
      }
    }
    return folded;
  }

  /**
   * Numbers the candidate sets of the mentions, so that mentions with the same several
   * candidates, in any order, get the same number.
   *
   * @param hits The candidates of every mention.
   * @return The candidate set number of every mention, {@value #NO_CANDIDATE_SET} for a
   *     mention with fewer than two candidates.
   */
  private int[] candidateSetIds(List<List<GazetteerMatch>> hits) {
    final Map<Set<GazetteerEntry>, Integer> idsBySet = new HashMap<>();
    final int[] ids = new int[hits.size()];
    for (int m = 0; m < ids.length; m++) {
      final Set<GazetteerEntry> entries = new HashSet<>();
      for (final GazetteerMatch match : hits.get(m)) {
        entries.add(match.entry());
      }
      ids[m] = entries.size() < 2 ? NO_CANDIDATE_SET
          : idsBySet.computeIfAbsent(entries, unused -> idsBySet.size());
    }
    return ids;
  }

  /**
   * Finds the mentions that repeat a mention: those with its folded name, and those with
   * its several candidates, as a misspelling of the name has.
   *
   * @param m               The index of the mention.
   * @param mentions        The mention spans.
   * @param nameIds         The folded name id of every mention.
   * @param candidateSetIds The candidate set number of every mention.
   * @return The spans of the repeats, the mention's own among them.
   */
  private List<Span> repeatsOf(int m, List<Span> mentions, int[] nameIds,
      int[] candidateSetIds) {
    final List<Span> repeats = new ArrayList<>();
    for (int j = 0; j < mentions.size(); j++) {
      if (nameIds[j] == nameIds[m] || (candidateSetIds[m] != NO_CANDIDATE_SET
          && candidateSetIds[j] == candidateSetIds[m])) {
        repeats.add(mentions.get(j));
      }
    }
    return repeats;
  }

  /**
   * Collects the settings of a {@link GeoEntityLinker}. Not thread-safe.
   *
   * @since 3.0.0
   */
  public static final class Builder {

    private final Gazetteer gazetteer;
    private FuzzyMetric metric = FuzzyMetric.COMBINED;
    private double minSimilarity = DEFAULT_MIN_SIMILARITY;
    private LinkerWeights weights = LinkerWeights.DEFAULT;
    private int geohashPrecision = DEFAULT_GEOHASH_PRECISION;
    private double countryDecay = DEFAULT_DECAY;
    private double provinceDecay = DEFAULT_DECAY;
    private int maxCandidates = DEFAULT_MAX_CANDIDATES;

    /**
     * Starts a builder.
     *
     * @param gazetteer The gazetteer to resolve against.
     */
    private Builder(Gazetteer gazetteer) {
      this.gazetteer = gazetteer;
    }

    /**
     * Sets the name similarity metric; the default is {@link FuzzyMetric#COMBINED}.
     *
     * @param metric The metric. Must not be {@code null}.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code metric} is {@code null}.
     */
    public Builder fuzzyMetric(FuzzyMetric metric) {
      this.metric = ParamChecks.requireNonNullArg(metric, "metric");
      return this;
    }

    /**
     * Sets the lowest name similarity of a candidate; the default is
     * {@value #DEFAULT_MIN_SIMILARITY}.
     *
     * @param minSimilarity The threshold in {@code [0, 1]}; 1 accepts exact names only.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code minSimilarity} is not in
     *     {@code [0, 1]}.
     */
    public Builder minSimilarity(double minSimilarity) {
      this.minSimilarity = GazetteerIndex.requireThreshold(minSimilarity);
      return this;
    }

    /**
     * Sets the score weights; the default is {@link LinkerWeights#DEFAULT}.
     *
     * @param weights The weights. Must not be {@code null}.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code weights} is {@code null}.
     */
    public Builder weights(LinkerWeights weights) {
      this.weights = ParamChecks.requireNonNullArg(weights, "weights");
      return this;
    }

    /**
     * Sets the Geohash length candidates are compared with; the default is
     * {@value #DEFAULT_GEOHASH_PRECISION}.
     *
     * @param precision The length, from 1 to 12.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code precision} is out of range.
     */
    public Builder geohashPrecision(int precision) {
      if (precision < 1 || precision > Geohash.MAX_PRECISION) {
        throw new IllegalArgumentException("geohashPrecision must be in [1, "
            + Geohash.MAX_PRECISION + "], got: " + precision);
      }
      this.geohashPrecision = precision;
      return this;
    }

    /**
     * Sets the gap, in code points, at which the weight of country evidence drops to 0.5;
     * the default is {@value #DEFAULT_DECAY}.
     *
     * @param decay The gap. Must be finite and at least 1.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code decay} is below 1 or not finite.
     */
    public Builder countryDecay(double decay) {
      this.countryDecay = requireDecay(decay, "countryDecay");
      return this;
    }

    /**
     * Sets the gap, in code points, at which the weight of region evidence drops to 0.5;
     * the default is {@value #DEFAULT_DECAY}.
     *
     * @param decay The gap. Must be finite and at least 1.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code decay} is below 1 or not finite.
     */
    public Builder provinceDecay(double decay) {
      this.provinceDecay = requireDecay(decay, "provinceDecay");
      return this;
    }

    /**
     * Sets the number of ranked candidates per mention; the default is
     * {@value #DEFAULT_MAX_CANDIDATES}. At least 25 candidates are retrieved for context.
     *
     * @param maxCandidates The number. Must be positive.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code maxCandidates} is not positive.
     */
    public Builder maxCandidates(int maxCandidates) {
      this.maxCandidates = ParamChecks.requirePositive(maxCandidates, "maxCandidates");
      return this;
    }

    /**
     * Creates the linker.
     *
     * @return A new immutable linker with these settings.
     */
    public GeoEntityLinker build() {
      return new GeoEntityLinker(this);
    }

    /**
     * Checks a decay gap.
     *
     * @param decay The gap.
     * @param name  The setting name, for the failure message.
     * @return The gap.
     * @throws IllegalArgumentException Thrown if {@code decay} is below 1 or not finite.
     */
    private double requireDecay(double decay, String name) {
      ParamChecks.requireFinite(decay, name);
      if (decay < 1.0) {
        throw new IllegalArgumentException(name + " must be at least 1, got: " + decay);
      }
      return decay;
    }
  }
}
