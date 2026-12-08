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
import java.util.List;
import java.util.Map;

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
 * population favorite. Mentions with the same normalized name do not count as evidence for each
 * other, so a repeated name cannot confirm itself.</p>
 *
 * <p>{@link #resolve(CharSequence, List)} returns each mention's best candidate with its
 * combined score as the confidence; {@link #link(CharSequence, List)} returns the ranked
 * candidates with every score. Distances in the text are counted in UTF-16 characters.
 * Instances are immutable and thread-safe when the supplied {@link Gazetteer} is.</p>
 *
 * @since 3.0.0
 */
public final class GeoEntityLinker implements Geocoder {

  /** The default lowest name similarity of a candidate. */
  public static final double DEFAULT_MIN_SIMILARITY = 0.8;

  /** The default Geohash length, cells about 40 km wide. */
  public static final int DEFAULT_GEOHASH_PRECISION = 4;

  /** The default gap, in characters, at which country and region evidence weight drops to 0.5. */
  public static final double DEFAULT_DECAY = 250.0;

  /** The default number of ranked candidates per mention. */
  public static final int DEFAULT_MAX_CANDIDATES = 5;

  /** The fewest candidates retrieved per mention, so context comes from more than the cap. */
  private static final int MIN_RETRIEVAL = 25;

  /** The weight of a country or region named by another mention's best candidate. */
  private static final double CANDIDATE_SIGNAL_WEIGHT = 0.5;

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
    final Map<String, List<GazetteerMatch>> hitsBySurface = new HashMap<>();
    final List<List<GazetteerMatch>> hits = new ArrayList<>(count);
    final List<List<String>> hashes = new ArrayList<>(count);
    final int[] keyIds = new int[count];
    final Map<String, Integer> keyIdsByKey = new HashMap<>();
    final List<Evidence<CountryProximity.Signal>> countryEvidence = new ArrayList<>();
    final List<Evidence<ProvinceProximity.Signal>> provinceEvidence = new ArrayList<>();
    for (int m = 0; m < count; m++) {
      final Span mention = locationMentions.get(m);
      final String surface = text.subSequence(mention.getStart(), mention.getEnd()).toString();
      List<GazetteerMatch> found = hitsBySurface.get(surface);
      if (found == null) {
        found = gazetteer.lookupFuzzy(surface, metric, minSimilarity, retrieval);
        hitsBySurface.put(surface, found);
      }
      hits.add(found);
      keyIds[m] = keyIdsByKey.computeIfAbsent(GazetteerIndex.foldKey(surface),
          unused -> keyIdsByKey.size());
      final List<String> cells = new ArrayList<>(found.size());
      for (int c = 0; c < found.size(); c++) {
        final GazetteerEntry entry = found.get(c).entry();
        cells.add(Geohash.encode(entry.location(), geohash.precision()));
        final double weight = CANDIDATE_SIGNAL_WEIGHT * found.get(c).similarity() / (1.0 + c);
        if (entry.countryCode() != null) {
          countryEvidence.add(new Evidence<>(keyIds[m],
              new CountryProximity.Signal(mention, entry.countryCode(), weight)));
        }
        for (final String region : foldAll(entry.containment())) {
          provinceEvidence.add(new Evidence<>(keyIds[m],
              new ProvinceProximity.Signal(mention, region, weight)));
        }
      }
      hashes.add(cells);
    }

    final double[][] geohashScores = geohashScores(hashes, keyIds);
    final DocumentWords words = new DocumentWords(text, locationMentions);
    final List<CountryProximity.Signal> textCountries = country.textSignals(words);
    final List<List<LinkedCandidate>> linked = new ArrayList<>(count);
    for (int m = 0; m < count; m++) {
      final List<GazetteerMatch> found = hits.get(m);
      if (found.isEmpty()) {
        linked.add(List.of());
        continue;
      }
      final Span mention = locationMentions.get(m);
      final List<CountryProximity.Signal> countries = new ArrayList<>(textCountries);
      countries.addAll(othersOf(countryEvidence, keyIds[m]));
      final List<ProvinceProximity.Signal> regions = othersOf(provinceEvidence, keyIds[m]);
      double maxLogPopulation = 0.0;
      for (final GazetteerMatch match : found) {
        maxLogPopulation = Math.max(maxLogPopulation, Math.log1p(match.entry().population()));
      }
      final List<LinkedCandidate> ranked = new ArrayList<>(found.size());
      for (int c = 0; c < found.size(); c++) {
        final GazetteerEntry entry = found.get(c).entry();
        final double fuzzyScore = found.get(c).similarity();
        final double countryScore = country.score(mention, entry.countryCode(), countries);
        final double provinceScore =
            province.score(mention, foldAll(entry.containment()), regions, words);
        final double populationScore = maxLogPopulation <= 0.0 ? 0.5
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
   * Scores every candidate's spatial closeness. Mentions with the same name and the same
   * candidate cells skip the same mentions and so get the same scores; the first of them is
   * scored and the rest share its scores.
   *
   * @param hashes The candidate cells of every mention.
   * @param keyIds The folded name id of every mention.
   * @return The scores, by mention and candidate.
   */
  private double[][] geohashScores(List<List<String>> hashes, int[] keyIds) {
    final Map<String, double[]> centres = new HashMap<>();
    for (final List<String> cells : hashes) {
      for (final String cell : cells) {
        centres.computeIfAbsent(cell, Geohash::decode);
      }
    }
    final Map<List<String>, Integer> listIdsByList = new HashMap<>();
    final int[] listIds = new int[hashes.size()];
    for (int m = 0; m < hashes.size(); m++) {
      listIds[m] = listIdsByList.computeIfAbsent(hashes.get(m), unused -> listIdsByList.size());
    }
    final Map<Long, double[]> scoredByGroup = new HashMap<>();
    final double[][] scores = new double[hashes.size()][];
    for (int m = 0; m < hashes.size(); m++) {
      final long group = ((long) keyIds[m] << 32) | listIds[m];
      final double[] earlier = scoredByGroup.get(group);
      if (earlier != null) {
        scores[m] = earlier;
        continue;
      }
      final List<String> cells = hashes.get(m);
      scores[m] = new double[cells.size()];
      for (int c = 0; c < cells.size(); c++) {
        final String cell = cells.get(c);
        int others = 0;
        double support = 0.0;
        for (int j = 0; j < hashes.size(); j++) {
          final List<String> other = hashes.get(j);
          if (j == m || other.isEmpty() || keyIds[j] == keyIds[m]
              || (other.size() > 1 && listIds[j] == listIds[m])) {
            continue;
          }
          double best = 0.0;
          for (final String otherCell : other) {
            best = Math.max(best,
                geohash.support(cell, centres.get(cell), otherCell, centres.get(otherCell)));
          }
          others++;
          support += best;
        }
        scores[m][c] = geohash.mean(others, support);
      }
      scoredByGroup.put(group, scores[m]);
    }
    return scores;
  }

  /**
   * Folds region names, leaving out those without a word.
   *
   * @param names The names.
   * @return The folded names.
   */
  private static List<String> foldAll(List<String> names) {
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
   * Selects the evidence of mentions with another folded name.
   *
   * @param evidence All candidate evidence.
   * @param keyId    The folded name id of the scored mention.
   * @param <S>      The signal type.
   * @return The signals of the other names.
   */
  private static <S> List<S> othersOf(List<Evidence<S>> evidence, int keyId) {
    final List<S> signals = new ArrayList<>();
    for (final Evidence<S> item : evidence) {
      if (item.keyId() != keyId) {
        signals.add(item.signal());
      }
    }
    return signals;
  }

  /**
   * A signal from a mention's candidate, with the folded name id of that mention.
   *
   * @param keyId  The folded name id.
   * @param signal The signal.
   * @param <S>    The signal type.
   */
  private record Evidence<S>(int keyId, S signal) {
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
      if (!(minSimilarity >= 0.0 && minSimilarity <= 1.0)) {
        throw new IllegalArgumentException(
            "minSimilarity must be in [0, 1], got: " + minSimilarity);
      }
      this.minSimilarity = minSimilarity;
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
        throw new IllegalArgumentException(
            "precision must be in [1, " + Geohash.MAX_PRECISION + "], got: " + precision);
      }
      this.geohashPrecision = precision;
      return this;
    }

    /**
     * Sets the gap, in characters, at which the weight of country evidence drops to
     * 0.5; the default
     * is {@value #DEFAULT_DECAY}.
     *
     * @param decay The gap. Must be finite and at least 1.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code decay} is below 1 or not finite.
     */
    public Builder countryDecay(double decay) {
      this.countryDecay = requireDecay(decay);
      return this;
    }

    /**
     * Sets the gap, in characters, at which the weight of region evidence drops to
     * 0.5; the default is
     * {@value #DEFAULT_DECAY}.
     *
     * @param decay The gap. Must be finite and at least 1.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code decay} is below 1 or not finite.
     */
    public Builder provinceDecay(double decay) {
      this.provinceDecay = requireDecay(decay);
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
     * @return The gap.
     * @throws IllegalArgumentException Thrown if {@code decay} is below 1 or not finite.
     */
    private static double requireDecay(double decay) {
      if (!(decay >= 1.0 && decay < Double.POSITIVE_INFINITY)) {
        throw new IllegalArgumentException("decay must be finite and at least 1, got: " + decay);
      }
      return decay;
    }
  }
}
