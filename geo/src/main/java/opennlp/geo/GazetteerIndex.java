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

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.geo.FuzzyMetric;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GazetteerMatch;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;
import opennlp.tools.util.normalizer.InvisibleCharSequenceNormalizer;
import opennlp.tools.util.normalizer.QuoteCharSequenceNormalizer;
import opennlp.tools.util.normalizer.Term;
import opennlp.tools.util.normalizer.TermAnalyzer;

/**
 * The one in-memory index behind every {@link opennlp.tools.geo.Gazetteer} of this module:
 * entries keyed by the folded form of every name variant, by (source, record id), and by
 * country, where the country representative is the first entry in
 * {@link CandidateRanking#BY_PRIOR} order.
 *
 * <p>Names and queries share one folding rule, {@link #foldKey(CharSequence)}: the
 * <a href="https://unicode.org/reports/tr29/">UAX&#160;#29</a> word tokens of the name, each
 * normalized to NFKC, full case folded, accent folded, with typographic apostrophes folded to
 * the ASCII apostrophe and invisible format characters removed, joined by one space. Every
 * name is folded once, when it is indexed; a lookup folds only the query. A
 * canonical name that folds to an empty key is rejected because no query could ever reach the
 * record; an alternate name that does is rejected or skipped as the loader's
 * {@link UnmatchableAlternates} policy says.</p>
 *
 * <p>Instances are immutable and thread-safe; a {@link Builder} collects entries, and
 * {@link #load(InputStream, boolean, RowParser, UnmatchableAlternates)} is the shared read loop of
 * the file loaders.</p>
 */
@ThreadSafe
final class GazetteerIndex {

  /** What a {@link Builder} does with an alternate name that folds to an empty match key. */
  enum UnmatchableAlternates {

    /** Reject the entry; for hand-written tables the author can correct. */
    REJECT,

    /** Leave that alternate name out of the index; for downloaded tables nobody can edit. */
    SKIP
  }

  /** Receives the data lines of a table, one call per line. */
  @FunctionalInterface
  interface LineConsumer {

    /**
     * Accepts one data line.
     *
     * @param line       The data line; never blank and never a skipped comment line.
     * @param lineNumber The one-based line number, for format-error messages.
     * @throws InvalidFormatException Thrown if the line is not valid in the table's format.
     */
    void accept(String line, int lineNumber) throws InvalidFormatException;
  }

  /** Parses one data line of a gazetteer table into an entry. */
  @FunctionalInterface
  interface RowParser {

    /**
     * Parses one data line.
     *
     * @param line       The data line; never blank and never a skipped comment line.
     * @param lineNumber The one-based line number, for format-error messages.
     * @return The parsed entry. Never {@code null}.
     * @throws InvalidFormatException Thrown if the line is not a valid row.
     */
    GazetteerEntry parse(String line, int lineNumber) throws InvalidFormatException;
  }

  /**
   * The folding chain applied to each word token of indexed names and queries. NFKC folds
   * compatibility forms such as ligatures and fullwidth or halfwidth letters. Unicode full case
   * folding has no locale, so the index does not depend on the JVM's default {@link Locale}: it
   * folds the sharp s to {@code ss}, the Greek final sigma to the medial form, and the Turkish
   * dotted capital I (U+0130) to {@code i} with a combining dot, which accent folding drops.
   * Accent folding also maps the dotless {@code ı} (U+0131) to {@code i}. Stateless and
   * thread-safe.
   */
  private static final TermAnalyzer FOLD =
      TermAnalyzer.builder().nfkc().fullCaseFold().accentFold().build();

  /** Folds the typographic and modifier apostrophes inside a word token to the ASCII one. */
  private static final CharSequenceNormalizer QUOTES = QuoteCharSequenceNormalizer.getInstance();

  /** Removes invisible format characters, such as a soft hyphen, from a word token. */
  private static final CharSequenceNormalizer INVISIBLES =
      InvisibleCharSequenceNormalizer.getInstance();

  /**
   * The {@link StringUtil#split(CharSequence, char, int)} limit that keeps every empty field,
   * including trailing ones, so a row's column count is the separator count plus one.
   */
  static final int KEEP_EMPTY_FIELDS = -1;

  /** Matches by similarity descending, then candidates by the population prior. */
  private static final Comparator<GazetteerMatch> BY_SIMILARITY =
      Comparator.comparingDouble(GazetteerMatch::similarity).reversed()
          .thenComparing(GazetteerMatch::entry, CandidateRanking.BY_PRIOR);

  private final Map<String, List<GazetteerEntry>> byName;
  /** Every match key, by length in code points and then by key. */
  private final String[] keysByLength;
  /** The length in code points of each key of {@link #keysByLength}. */
  private final int[] keyLengths;
  private final Map<IdKey, GazetteerEntry> byId;
  private final Map<String, GazetteerEntry> byCountry;
  private final Set<String> sources;

  /**
   * Freezes the builder's maps: every candidate list is ranked by the population prior and
   * copied into an immutable list.
   *
   * @param builder The builder whose entries this index serves. Must not be {@code null}.
   */
  private GazetteerIndex(Builder builder) {
    final Map<String, List<GazetteerEntry>> ranked = new HashMap<>(builder.byName.size() * 2);
    for (final Map.Entry<String, List<GazetteerEntry>> indexed : builder.byName.entrySet()) {
      final List<GazetteerEntry> candidates = indexed.getValue();
      candidates.sort(CandidateRanking.BY_PRIOR);
      ranked.put(indexed.getKey(), List.copyOf(candidates));
    }
    this.byName = ranked;
    this.keysByLength = ranked.keySet().toArray(new String[0]);
    Arrays.sort(keysByLength, Comparator.comparingInt(this::codePointLength)
        .thenComparing(Comparator.naturalOrder()));
    this.keyLengths = new int[keysByLength.length];
    for (int i = 0; i < keysByLength.length; i++) {
      keyLengths[i] = codePointLength(keysByLength[i]);
    }
    this.byId = Map.copyOf(builder.byId);
    this.byCountry = Map.copyOf(builder.byCountry);
    this.sources = Set.copyOf(builder.sources);
  }

  /**
   * Indexes caller-supplied entries, the path of the bundled and in-memory gazetteers.
   *
   * @param entries The entries to index. Must not be {@code null} or contain {@code null}.
   * @return The index over the entries.
   * @throws IllegalArgumentException Thrown if {@code entries} is {@code null}, contains a
   *     {@code null} element, contains two entries with the same (source, recordId), or
   *     contains an entry with a name that folds to an empty match key.
   */
  static GazetteerIndex of(List<GazetteerEntry> entries) {
    ParamChecks.requireNonNullArg(entries, "entries");
    final Builder builder = new Builder(UnmatchableAlternates.REJECT);
    for (final GazetteerEntry entry : entries) {
      if (entry == null) {
        throw new IllegalArgumentException("entries must not contain a null element");
      }
      if (!builder.add(entry)) {
        throw new IllegalArgumentException("Duplicate gazetteer record for source "
            + entry.source() + " and recordId " + entry.recordId());
      }
    }
    return builder.build();
  }

  /**
   * Reads a table into an index: every line is passed to {@code parser} with its one-based
   * line number, except blank lines and, when {@code skipComments} is set, lines starting with
   * {@code #}. A byte order mark at the start of the content is not part of the first line.
   *
   * @param in           The table content, read fully as UTF-8 but not closed.
   * @param skipComments Whether lines starting with {@code #} are skipped.
   * @param parser       The row parser of the caller's table format.
   * @param alternates   What to do with an alternate name that folds to an empty match key.
   * @return The index over the parsed entries.
   * @throws IOException Thrown if reading fails.
   * @throws InvalidFormatException Thrown if the content has no data rows, a row repeats a
   *     record id, a canonical name (or, under {@link UnmatchableAlternates#REJECT}, an
   *     alternate name) folds to an empty match key, or from {@code parser} for a malformed row.
   */
  static GazetteerIndex load(InputStream in, boolean skipComments, RowParser parser,
                             UnmatchableAlternates alternates) throws IOException {
    final Builder builder = new Builder(alternates);
    readDataLines(in, skipComments, (line, lineNumber) -> {
      final GazetteerEntry entry = parser.parse(line, lineNumber);
      final boolean added;
      try {
        added = builder.add(entry);
      } catch (IllegalArgumentException e) {
        throw new InvalidFormatException("line " + lineNumber + ": " + e.getMessage(), e);
      }
      if (!added) {
        throw new InvalidFormatException(
            "line " + lineNumber + " repeats record id: " + entry.recordId());
      }
    });
    if (builder.isEmpty()) {
      throw new InvalidFormatException("the table contains no rows");
    }
    return builder.build();
  }

  /**
   * The shared read loop of the line-based table formats: passes every line of the content to
   * {@code consumer} with its one-based line number, except blank lines and, when
   * {@code skipComments} is set, lines starting with {@code #}. The content is read as strict
   * UTF-8, and a byte order mark at its start is not part of the first line.
   *
   * @param in           The table content, read fully but not closed.
   * @param skipComments Whether lines starting with {@code #} are skipped.
   * @param consumer     Receives the data lines.
   * @throws IOException Thrown if reading fails, including malformed UTF-8.
   * @throws InvalidFormatException Thrown from {@code consumer} for an invalid line.
   */
  static void readDataLines(InputStream in, boolean skipComments, LineConsumer consumer)
      throws IOException {
    final BufferedReader reader = utf8Reader(in);
    String line;
    int lineNumber = 0;
    while ((line = reader.readLine()) != null) {
      lineNumber++;
      if (!StringUtil.isUnicodeBlank(line) && !(skipComments && line.charAt(0) == '#')) {
        consumer.accept(line, lineNumber);
      }
    }
  }

  /**
   * Finds the candidates indexed under a name.
   *
   * @param name The name to look up, folded like the indexed names. Must not be {@code null}.
   * @return The candidates in {@link CandidateRanking#BY_PRIOR} order, as an immutable list;
   *     empty when nothing matches or {@code name} has no word token.
   * @throws IllegalArgumentException Thrown if {@code name} is {@code null}.
   */
  List<GazetteerEntry> lookup(CharSequence name) {
    ParamChecks.requireNonNullArg(name, "name");
    final String key = foldKey(name);
    if (key.isEmpty()) {
      return List.of();
    }
    final List<GazetteerEntry> found = byName.get(key);
    return found == null ? List.of() : found;
  }

  /**
   * Finds the candidates whose names are equal or close to a query. Exact matches come
   * first at similarity 1. When they leave room under {@code limit}, every key with a length
   * in code points that the metric's {@link FuzzyMetric#maxSimilarity(int, int) bound} lets
   * through is scored against the folded query, and the entries of the best keys are added,
   * each entry once at its best similarity. Entries tied with the last accepted similarity
   * are all considered, so the population prior and not the key order picks among them.
   *
   * @param name          The query, folded like the indexed names. Must not be {@code null}.
   * @param metric        The similarity metric. Must not be {@code null}.
   * @param minSimilarity The lowest similarity a match may have, in {@code [0, 1]}.
   * @param limit         The most matches to return. Must be positive.
   * @return The matches by similarity descending, then by the population prior.
   * @throws IllegalArgumentException Thrown if an argument breaks its constraint.
   */
  List<GazetteerMatch> lookupFuzzy(CharSequence name, FuzzyMetric metric, double minSimilarity,
      int limit) {
    validateFuzzyArguments(name, metric, minSimilarity, limit);
    final String key = foldKey(name);
    if (key.isEmpty()) {
      return List.of();
    }
    final Set<GazetteerEntry> seen = Collections.newSetFromMap(new IdentityHashMap<>());
    final List<GazetteerMatch> matches = new ArrayList<>();
    for (final GazetteerEntry entry : byName.getOrDefault(key, List.of())) {
      seen.add(entry);
      matches.add(new GazetteerMatch(entry, 1.0));
    }
    if (minSimilarity < 1.0 && matches.size() < limit) {
      final List<KeyHit> hits = nearKeys(key, metric, minSimilarity);
      double cutoff = Double.NaN;
      for (final KeyHit hit : hits) {
        if (hit.similarity() < cutoff) {
          break;
        }
        for (final GazetteerEntry entry : byName.get(hit.key())) {
          if (seen.add(entry)) {
            matches.add(new GazetteerMatch(entry, hit.similarity()));
            if (matches.size() >= limit && Double.isNaN(cutoff)) {
              cutoff = hit.similarity();
            }
          }
        }
      }
    }
    matches.sort(BY_SIMILARITY);
    return List.copyOf(matches.subList(0, Math.min(limit, matches.size())));
  }

  /**
   * Scores the keys other than {@code key} with a length that can reach the threshold.
   *
   * @param key           The folded query.
   * @param metric        The similarity metric.
   * @param minSimilarity The threshold.
   * @return The keys at or above the threshold, by similarity descending, then by key.
   */
  private List<KeyHit> nearKeys(String key, FuzzyMetric metric, double minSimilarity) {
    final int length = codePointLength(key);
    // The bound peaks at the query's own length and falls for shorter and longer keys, so the accepted
    // lengths form one range.
    int shortest = length;
    while (shortest > 1 && metric.maxSimilarity(length, shortest - 1) >= minSimilarity) {
      shortest--;
    }
    final int longestKey = keyLengths.length == 0 ? 0 : keyLengths[keyLengths.length - 1];
    int longest = length;
    while (longest < longestKey && metric.maxSimilarity(length, longest + 1) >= minSimilarity) {
      longest++;
    }
    final List<KeyHit> hits = new ArrayList<>();
    for (int i = firstIndexOfLength(shortest); i < keyLengths.length && keyLengths[i] <= longest;
         i++) {
      final String candidate = keysByLength[i];
      if (!candidate.equals(key)) {
        final double similarity = metric.similarity(key, candidate);
        if (similarity >= minSimilarity) {
          hits.add(new KeyHit(candidate, similarity));
        }
      }
    }
    hits.sort(Comparator.comparingDouble(KeyHit::similarity).reversed()
        .thenComparing(KeyHit::key));
    return hits;
  }

  /**
   * Finds the first key of at least a given length.
   *
   * @param length The length in code points.
   * @return The index of the first key of {@link #keysByLength} that long or longer.
   */
  private int firstIndexOfLength(int length) {
    int low = 0;
    int high = keyLengths.length;
    while (low < high) {
      final int middle = (low + high) >>> 1;
      if (keyLengths[middle] < length) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  /**
   * Checks the arguments of a fuzzy lookup as
   * {@link opennlp.tools.geo.Gazetteer#lookupFuzzy(CharSequence, FuzzyMetric, double, int)}
   * documents them.
   *
   * @param name          The query.
   * @param metric        The similarity metric.
   * @param minSimilarity The threshold.
   * @param limit         The most matches to return.
   * @throws IllegalArgumentException Thrown if {@code name} or {@code metric} is {@code null},
   *     {@code minSimilarity} is not in {@code [0, 1]}, or {@code limit} is not positive.
   */
  static void validateFuzzyArguments(CharSequence name, FuzzyMetric metric,
      double minSimilarity, int limit) {
    ParamChecks.requireNonNullArg(name, "name");
    ParamChecks.requireNonNullArg(metric, "metric");
    requireThreshold(minSimilarity);
    ParamChecks.requirePositive(limit, "limit");
  }

  /**
   * Checks the lowest similarity a fuzzy match may have.
   *
   * @param minSimilarity The threshold.
   * @return The threshold.
   * @throws IllegalArgumentException Thrown if {@code minSimilarity} is not in {@code [0, 1]},
   *     including {@code NaN}.
   */
  static double requireThreshold(double minSimilarity) {
    if (!(minSimilarity >= 0.0 && minSimilarity <= 1.0)) {
      throw new IllegalArgumentException("minSimilarity must be in [0, 1], got: " + minSimilarity);
    }
    return minSimilarity;
  }

  /**
   * {@return the length of a key in code points}
   *
   * @param key The key.
   */
  private int codePointLength(String key) {
    return key.codePointCount(0, key.length());
  }

  /**
   * One key the fuzzy search accepted.
   *
   * @param key        The match key.
   * @param similarity Its similarity to the query.
   */
  private record KeyHit(String key, double similarity) {
  }

  /**
   * Finds the entry with a source-scoped record id; neither part is folded.
   *
   * @param source   The dataset identifier. Must not be {@code null}.
   * @param recordId The record id within that dataset. Must not be {@code null}.
   * @return The entry, or empty when no entry has that id.
   * @throws IllegalArgumentException Thrown if {@code source} or {@code recordId} is
   *     {@code null}.
   */
  Optional<GazetteerEntry> byId(String source, String recordId) {
    ParamChecks.requireNonNullArg(source, "source");
    ParamChecks.requireNonNullArg(recordId, "recordId");
    return Optional.ofNullable(byId.get(new IdKey(source, recordId)));
  }

  /**
   * Finds the first entry of a country in {@link CandidateRanking#BY_PRIOR} order.
   *
   * @param isoCountryCode The <a href="https://www.iso.org/iso-3166-country-codes.html">ISO
   *                       3166-1</a> alpha-2 code, two ASCII letters of either case. Must
   *                       not be {@code null}.
   * @return The most populous entry, or empty when the code is well-formed but unknown.
   * @throws IllegalArgumentException Thrown if {@code isoCountryCode} is {@code null} or is not
   *     two ASCII letters.
   */
  Optional<GazetteerEntry> byRegion(String isoCountryCode) {
    return Optional.ofNullable(byCountry.get(normalizeRegionCode(isoCountryCode)));
  }

  /** {@return the dataset identifiers of the indexed entries, as an immutable set} */
  Set<String> sources() {
    return sources;
  }

  /**
   * Folds one name or query to its match key: the UAX&#160;#29 word tokens, each folded by
   * {@link #FOLD}, with apostrophes folded and invisible format characters removed, joined by
   * single spaces. Line breaks, repeated spaces, punctuation and any other Unicode whitespace
   * between the tokens fold away with the segmentation.
   *
   * @param name The name to fold. Must not be {@code null}.
   * @return The match key, or empty when the name has no word token.
   */
  static String foldKey(CharSequence name) {
    final StringBuilder key = new StringBuilder(name.length());
    for (final Term term : FOLD.analyze(name)) {
      if (!key.isEmpty()) {
        key.append(' ');
      }
      key.append(foldWord(term));
    }
    return key.toString();
  }

  /**
   * Splits a text into its UAX&#160;#29 word tokens, each folded as
   * {@link #foldKey(CharSequence)} folds it, so a name occurs in the text where the keys of
   * consecutive words, joined by one space, equal the name's match key. A token that folds to
   * nothing is left out.
   *
   * @param text The text to split. Must not be {@code null}.
   * @return The folded words with their spans in the text, left to right.
   */
  static List<FoldedWord> foldWords(CharSequence text) {
    final List<FoldedWord> words = new ArrayList<>();
    for (final Term term : FOLD.analyze(text)) {
      final String key = foldWord(term);
      if (!key.isEmpty()) {
        words.add(new FoldedWord(term.span(), key));
      }
    }
    return words;
  }

  /**
   * {@return one word token folded by {@link #FOLD}, with apostrophes folded and invisible
   * format characters removed}
   *
   * @param term The word token.
   */
  private static String foldWord(Term term) {
    return INVISIBLES.normalize(QUOTES.normalize(term.normalized())).toString();
  }

  /**
   * One word token of a text, folded as names are.
   *
   * @param span The span of the token in the text.
   * @param key  The folded token, never empty.
   */
  record FoldedWord(Span span, String key) {
  }

  /**
   * Validates an ISO 3166-1 alpha-2 region code and folds it to its canonical uppercase form.
   *
   * @param isoCountryCode The code to validate. Must not be {@code null}.
   * @return The code with both letters upper-cased.
   * @throws IllegalArgumentException Thrown if {@code isoCountryCode} is {@code null} or is not
   *     two ASCII letters.
   */
  static String normalizeRegionCode(String isoCountryCode) {
    ParamChecks.requireNonNullArg(isoCountryCode, "isoCountryCode");
    if (isoCountryCode.length() != 2 || !StringUtil.isAsciiLetter(isoCountryCode.charAt(0))
        || !StringUtil.isAsciiLetter(isoCountryCode.charAt(1))) {
      throw new IllegalArgumentException(
          "isoCountryCode must be an ISO 3166-1 alpha-2 code (two ASCII letters), got: "
              + isoCountryCode);
    }
    return StringUtil.toUpperCase(isoCountryCode);
  }

  /**
   * Creates a reader that reports malformed UTF-8 instead of inserting replacement characters
   * and skips a byte order mark at the start of the content, so the mark is never part of the
   * first line or field. Closing the reader closes the input stream.
   *
   * @param in The input stream. Must not be {@code null}.
   * @return A buffered strict UTF-8 reader positioned after a leading byte order mark.
   * @throws IOException Thrown if reading the first character fails.
   * @throws IllegalArgumentException Thrown if {@code in} is {@code null}.
   */
  static BufferedReader utf8Reader(InputStream in) throws IOException {
    ParamChecks.requireNonNullArg(in, "in");
    final BufferedReader reader = new BufferedReader(new InputStreamReader(in,
        StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)));
    reader.mark(1);
    final int first = reader.read();
    if (first < 0 || !StringUtil.startsWithByteOrderMark(Character.toString(first))) {
      reader.reset();
    }
    return reader;
  }

  /** The composite identifier of one record; only (source, recordId) together are unique. */
  private record IdKey(String source, String recordId) {
  }

  /** Collects entries for one {@link GazetteerIndex}; not thread-safe, used by one loader. */
  static final class Builder {

    private final Map<String, List<GazetteerEntry>> byName = new HashMap<>();
    private final Map<IdKey, GazetteerEntry> byId = new HashMap<>();
    private final Map<String, GazetteerEntry> byCountry = new HashMap<>();
    private final Set<String> sources = new HashSet<>();
    private final UnmatchableAlternates alternates;

    /**
     * Starts an empty builder.
     *
     * @param alternates What to do with an alternate name that folds to an empty match key.
     */
    private Builder(UnmatchableAlternates alternates) {
      this.alternates = alternates;
    }

    /**
     * Indexes one entry under the folded form of its canonical and alternate names, its
     * (source, record id), and, when it has a country code, as that country's candidate
     * representative in {@link CandidateRanking#BY_PRIOR} order.
     *
     * @param entry The entry to index. Must not be {@code null}.
     * @return {@code true} if the entry was added, or {@code false} if its (source, record id)
     *     was present; a rejected entry changes nothing.
     * @throws IllegalArgumentException Thrown if the canonical name of {@code entry}, or under
     *     {@link UnmatchableAlternates#REJECT} one of its alternate names, folds to an empty
     *     match key, which would leave that name unreachable by lookup.
     */
    boolean add(GazetteerEntry entry) {
      final IdKey id = new IdKey(entry.source(), entry.recordId());
      if (byId.containsKey(id)) {
        return false;
      }
      // An entry whose names fold to the same key is listed once under it.
      final Set<String> keys = new LinkedHashSet<>();
      keys.add(requireMatchable(entry.name(), entry));
      for (final String alternate : entry.alternateNames()) {
        final String key = foldKey(alternate);
        if (!key.isEmpty()) {
          keys.add(key);
        } else if (alternates == UnmatchableAlternates.REJECT) {
          throw unmatchable(alternate, entry);
        }
      }
      byId.put(id, entry);
      sources.add(entry.source());
      for (final String key : keys) {
        byName.computeIfAbsent(key, unused -> new ArrayList<>(2)).add(entry);
      }
      if (entry.countryCode() != null) {
        byCountry.merge(entry.countryCode(), entry, (existing, candidate) ->
            CandidateRanking.BY_PRIOR.compare(candidate, existing) < 0 ? candidate : existing);
      }
      return true;
    }

    /** {@return {@code true} if nothing was added} */
    boolean isEmpty() {
      return byId.isEmpty();
    }

    /** {@return the immutable index over the added entries, ranked by the population prior} */
    GazetteerIndex build() {
      return new GazetteerIndex(this);
    }

    /**
     * Folds a name and rejects an empty result.
     *
     * @param name  The canonical or alternate name to fold. Must not be {@code null}.
     * @param entry The entry the name belongs to, named in the failure message.
     * @return The non-empty match key of {@code name}.
     * @throws IllegalArgumentException Thrown if {@code name} folds to an empty match key.
     */
    private String requireMatchable(String name, GazetteerEntry entry) {
      final String key = foldKey(name);
      if (key.isEmpty()) {
        throw unmatchable(name, entry);
      }
      return key;
    }

    /**
     * Builds the failure for a name that folds to an empty match key.
     *
     * @param name  The offending canonical or alternate name.
     * @param entry The entry the name belongs to.
     * @return The exception to throw.
     */
    private IllegalArgumentException unmatchable(String name, GazetteerEntry entry) {
      return new IllegalArgumentException("Name '" + name + "' of record " + entry.source()
          + ";" + entry.recordId() + " folds to an empty match key, so the record would be"
          + " unreachable by lookup");
    }
  }
}
