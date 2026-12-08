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
package opennlp.wordnet;

import java.util.ArrayList;
import java.util.List;

import opennlp.tools.lemmatizer.Lemmatizer;
import opennlp.tools.util.StringUtil;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.WordNetPOS;

/**
 * A {@link Lemmatizer} implementing the Morphy algorithm: exception-list lookup first, then the
 * per-part-of-speech detachment rules, with every rule-derived candidate validated
 * against a {@link LexicalKnowledgeBase} before it is returned. A token is folded with
 * locale-independent lowercase and spaces for underscores before lookup. Returned lemmas use
 * that folded form.
 *
 * <p>A noun ending in {@code -ful} keeps the ending while the rules apply to what precedes
 * it, so {@code spoonsful} gives {@code spoonful}. No rule applies to any other noun that ends
 * in {@code ss} or has at most two letters, so {@code boss} does not also give {@code bos}. A collocation, a token whose words are
 * separated by spaces, underscores or hyphens, is also lemmatized word by word: each word is
 * replaced by its first exception or validated rule result, or kept, and the joined result must
 * be in the lexicon, so {@code attorneys general} gives {@code attorney general}. A verb
 * collocation first tries inflecting only its first word, so {@code gives ground} gives
 * {@code give ground} even where {@code ground} is listed as a form of {@code grind}.</p>
 *
 * <p>Part-of-speech tags map to a {@link WordNetPOS} by their conventional Penn Treebank
 * prefixes ({@code N}, {@code V}, {@code J}, {@code R}), the names {@code ADJ} and {@code ADV},
 * and the one-letter WordNet codes {@code n}, {@code v}, {@code a}, {@code r}, and {@code s}
 * (satellite, treated as adjective), case-insensitively. A tag that maps to no part of speech
 * yields the unknown-word result.</p>
 *
 * <p>A token on an exception list yields the list's base forms, followed by the token itself
 * when the lexicon contains it, so {@code lay} as a verb gives {@code lie} and {@code lay};
 * the rules are not applied to it. The array form of {@link #lemmatize(String[], String[])}
 * returns the first lemma of the list form.</p>
 *
 * <p>Following {@code opennlp.tools.lemmatizer.DictionaryLemmatizer}, a token with no lemma
 * yields {@link #UNKNOWN_LEMMA} from {@link #lemmatize(String[], String[])} and a singleton list
 * of it from {@link #lemmatize(List, List)}. Both a lexicon and exception lists are required.
 * Concurrent use depends on the supplied {@link LexicalKnowledgeBase} implementation.</p>
 *
 * @since 3.0.0
 */
public final class MorphyLemmatizer implements Lemmatizer {

  /**
   * The output emitted for a token whose lemma is unknown, following the conventional
   * {@link Lemmatizer} unknown marker also used by
   * {@code opennlp.tools.lemmatizer.DictionaryLemmatizer}.
   */
  public static final String UNKNOWN_LEMMA = "O";

  private static final String TOKENS_NULL = "toks must not be null";
  private static final String TAGS_NULL = "tags must not be null";
  private static final String TOKEN_ELEMENT_NULL = "toks must not contain a null element";
  private static final String TAG_ELEMENT_NULL = "tags must not contain a null element";

  private static final String[][] NOUN_RULES = {
      {"s", ""}, {"ses", "s"}, {"xes", "x"}, {"zes", "z"},
      {"ches", "ch"}, {"shes", "sh"}, {"men", "man"}, {"ies", "y"},
  };

  private static final String[][] VERB_RULES = {
      {"s", ""}, {"ies", "y"}, {"es", "e"}, {"es", ""},
      {"ed", "e"}, {"ed", ""}, {"ing", "e"}, {"ing", ""},
  };

  private static final String[][] ADJECTIVE_RULES = {
      {"er", ""}, {"est", ""}, {"er", "e"}, {"est", "e"},
  };

  private static final String[][] NO_RULES = {};

  /** The noun ending kept while the rules apply to what precedes it. */
  private static final String FUL = "ful";

  /** The noun ending, as in {@code glass}, for which no rule applies. */
  private static final String DOUBLE_S = "ss";

  /** The length in code points up to which a noun is too short for a rule to apply. */
  private static final int SHORT_NOUN_LENGTH = 2;

  /** Separates the words of a folded collocation. */
  private static final char SPACE = ' ';

  /** Separates the words of a hyphenated collocation. */
  private static final char HYPHEN = '-';

  private final LexicalKnowledgeBase lexicon;
  private final MorphyExceptions exceptions;

  /**
   * Creates a Morphy lemmatizer over a loaded lexicon and exception lists.
   *
   * @param lexicon    The lexicon rule candidates are validated against. Must not be
   *                   {@code null}.
   * @param exceptions The irregular-form exception lists. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code lexicon} or {@code exceptions} is
   *     {@code null}.
   */
  public MorphyLemmatizer(LexicalKnowledgeBase lexicon, MorphyExceptions exceptions) {
    if (lexicon == null) {
      throw new IllegalArgumentException("lexicon must not be null");
    }
    if (exceptions == null) {
      throw new IllegalArgumentException("exceptions must not be null");
    }
    this.lexicon = lexicon;
    this.exceptions = exceptions;
  }

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code toks} or {@code tags} is {@code null},
   *     contains a {@code null} element, or the two differ in length.
   */
  @Override
  public String[] lemmatize(String[] toks, String[] tags) {
    if (toks == null) {
      throw new IllegalArgumentException(TOKENS_NULL);
    }
    if (tags == null) {
      throw new IllegalArgumentException(TAGS_NULL);
    }
    if (toks.length != tags.length) {
      throw new IllegalArgumentException("toks and tags must have the same length, got "
          + toks.length + " and " + tags.length);
    }
    final String[] lemmas = new String[toks.length];
    for (int i = 0; i < toks.length; i++) {
      if (toks[i] == null) {
        throw new IllegalArgumentException(TOKEN_ELEMENT_NULL);
      }
      if (tags[i] == null) {
        throw new IllegalArgumentException(TAG_ELEMENT_NULL);
      }
      final List<String> candidates = lemmasOf(toks[i], tags[i]);
      lemmas[i] = candidates.isEmpty() ? UNKNOWN_LEMMA : candidates.get(0);
    }
    return lemmas;
  }

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code toks} or {@code tags} is {@code null},
   *     contains a {@code null} element, or the two differ in size.
   */
  @Override
  public List<List<String>> lemmatize(List<String> toks, List<String> tags) {
    if (toks == null) {
      throw new IllegalArgumentException(TOKENS_NULL);
    }
    if (tags == null) {
      throw new IllegalArgumentException(TAGS_NULL);
    }
    if (toks.size() != tags.size()) {
      throw new IllegalArgumentException("toks and tags must have the same size, got "
          + toks.size() + " and " + tags.size());
    }
    final List<List<String>> lemmas = new ArrayList<>(toks.size());
    for (int i = 0; i < toks.size(); i++) {
      if (toks.get(i) == null) {
        throw new IllegalArgumentException(TOKEN_ELEMENT_NULL);
      }
      if (tags.get(i) == null) {
        throw new IllegalArgumentException(TAG_ELEMENT_NULL);
      }
      final List<String> candidates = lemmasOf(toks.get(i), tags.get(i));
      lemmas.add(candidates.isEmpty() ? List.of(UNKNOWN_LEMMA) : candidates);
    }
    return lemmas;
  }

  /**
   * Finds all lemmas of one token, most preferred first: the exception-list base forms followed
   * by the token itself when it is in the lexicon, or, for a token on no exception list, the
   * token itself, the rule results and the collocation results.
   *
   * @param token The token to lemmatize. Validated at the public boundary.
   * @param tag   The part-of-speech tag. Validated at the public boundary.
   * @return The candidate lemmas, empty when the word is unknown or the tag maps to no part of
   *     speech.
   */
  private List<String> lemmasOf(String token, String tag) {
    final WordNetPOS pos = posFromTag(tag);
    if (pos == null) {
      return List.of();
    }
    final String folded = LemmaFolding.fold(token);
    final List<String> irregular = exceptions.lookup(folded, pos);
    if (!irregular.isEmpty()) {
      if (irregular.contains(folded) || !lexicon.contains(folded, pos)) {
        return irregular;
      }
      final List<String> candidates = new ArrayList<>(irregular);
      candidates.add(folded);
      return candidates;
    }
    final List<String> candidates = new ArrayList<>(2);
    if (lexicon.contains(folded, pos)) {
      candidates.add(folded);
    }
    for (final String candidate : detach(folded, pos)) {
      addDistinct(candidates, candidate);
    }
    if (folded.indexOf(SPACE) >= 0 || folded.indexOf(HYPHEN) >= 0) {
      addCollocationLemmas(folded, pos, candidates);
    }
    return candidates;
  }

  /**
   * Applies the detachment rules to one word, keeping a noun's {@code -ful} ending aside. As in
   * WordNet's Morphy, no rule applies to any other noun that ends in {@code ss} or has at most
   * two letters.
   *
   * @param word The folded word.
   * @param pos The part of speech.
   * @return The rule results in the lexicon, in rule order, without repeats.
   */
  private List<String> detach(String word, WordNetPOS pos) {
    String stem = word;
    String ending = "";
    if (pos == WordNetPOS.NOUN) {
      if (word.length() > FUL.length() && word.endsWith(FUL)) {
        stem = word.substring(0, word.length() - FUL.length());
        ending = FUL;
      } else if (word.endsWith(DOUBLE_S)
          || word.codePointCount(0, word.length()) <= SHORT_NOUN_LENGTH) {
        return List.of();
      }
    }
    final List<String> results = new ArrayList<>(1);
    for (final String[] rule : rulesFor(pos)) {
      final String suffix = rule[0];
      if (stem.length() > suffix.length() && stem.endsWith(suffix)) {
        final String base = stem.substring(0, stem.length() - suffix.length()) + rule[1];
        final String candidate = base + ending;
        if (!results.contains(candidate) && lexicon.contains(base, pos)
            && (ending.isEmpty() || lexicon.contains(candidate, pos))) {
          results.add(candidate);
        }
      }
    }
    return results;
  }

  /**
   * Lemmatizes a collocation word by word and adds the results found in the lexicon.
   *
   * @param folded The folded collocation, holding a space or hyphen.
   * @param pos The part of speech.
   * @param candidates The candidates to add to, without repeats.
   */
  private void addCollocationLemmas(String folded, WordNetPOS pos, List<String> candidates) {
    final StringBuilder everyWord = new StringBuilder(folded.length());
    String firstWordOnly = null;
    int start = 0;
    for (int i = 0; i <= folded.length(); i++) {
      if (i < folded.length() && folded.charAt(i) != SPACE && folded.charAt(i) != HYPHEN) {
        continue;
      }
      final String word = folded.substring(start, i);
      final String lemma = word.isEmpty() ? null : lemmaOfWord(word, pos);
      everyWord.append(lemma == null ? word : lemma);
      if (start == 0) {
        firstWordOnly = lemma == null ? null : lemma + folded.substring(i);
      }
      if (i < folded.length()) {
        everyWord.append(folded.charAt(i));
      }
      start = i + 1;
    }
    if (pos == WordNetPOS.VERB && firstWordOnly != null && lexicon.contains(firstWordOnly, pos)) {
      addDistinct(candidates, firstWordOnly);
    }
    final String joined = everyWord.toString();
    if (!joined.equals(folded) && lexicon.contains(joined, pos)) {
      addDistinct(candidates, joined);
    }
  }

  /**
   * Finds the preferred lemma of one word of a collocation.
   *
   * @param word The folded word.
   * @param pos The part of speech.
   * @return The first exception-list base form, else the first validated rule result, else
   *     {@code null}.
   */
  private String lemmaOfWord(String word, WordNetPOS pos) {
    final List<String> irregular = exceptions.lookup(word, pos);
    if (!irregular.isEmpty()) {
      return irregular.get(0);
    }
    final List<String> detached = detach(word, pos);
    return detached.isEmpty() ? null : detached.get(0);
  }

  /**
   * Adds a candidate unless it is already present.
   *
   * @param candidates The candidates.
   * @param candidate The candidate to add.
   */
  private static void addDistinct(List<String> candidates, String candidate) {
    if (!candidates.contains(candidate)) {
      candidates.add(candidate);
    }
  }

  /**
   * Selects the detachment-rule table for a part of speech.
   *
   * @param pos The part of speech.
   * @return The suffix-substitution rules, empty for adverbs.
   */
  private String[][] rulesFor(WordNetPOS pos) {
    return switch (pos) {
      case NOUN -> NOUN_RULES;
      case VERB -> VERB_RULES;
      case ADJECTIVE -> ADJECTIVE_RULES;
      case ADVERB -> NO_RULES;
    };
  }

  /**
   * Maps a part-of-speech tag to a {@link WordNetPOS}. Package-private so tests can pin the
   * mapping directly.
   *
   * @param tag The tag to map. Must not be {@code null}.
   * @return The part of speech, or {@code null} when the tag names none.
   * @throws IllegalArgumentException Thrown if {@code tag} is {@code null}.
   */
  static WordNetPOS posFromTag(String tag) {
    if (tag == null) {
      throw new IllegalArgumentException("tag must not be null");
    }
    if (tag.isEmpty()) {
      return null;
    }
    final char first = tag.charAt(0);
    if ((first < 'A' || first > 'Z') && (first < 'a' || first > 'z')) {
      return null;
    }
    final String upper = StringUtil.toUpperCase(tag);
    if (upper.startsWith("ADJ")) {
      return WordNetPOS.ADJECTIVE;
    }
    if (upper.startsWith("ADV")) {
      return WordNetPOS.ADVERB;
    }
    return switch (upper.charAt(0)) {
      case 'N' -> WordNetPOS.NOUN;
      case 'V' -> WordNetPOS.VERB;
      case 'J' -> WordNetPOS.ADJECTIVE;
      // Codes a and s mean adjective only as one-letter tags; AUX, ADP and the like do not.
      case 'A', 'S' -> tag.length() == 1 ? WordNetPOS.ADJECTIVE : null;
      case 'R' -> WordNetPOS.ADVERB;
      default -> null;
    };
  }
}
