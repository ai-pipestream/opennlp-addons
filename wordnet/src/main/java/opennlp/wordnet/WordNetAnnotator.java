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
import java.util.Set;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.lemmatizer.Lemmatizer;
import opennlp.tools.lemmatizer.LemmatizerAnnotator;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;

/**
 * Adds the WordNet senses of each token, and optionally their lexical expansions, to a
 * document.
 *
 * <p>Each token is looked up as its lemma from the {@link LemmatizerAnnotator#LEMMAS} layer
 * when the document has one and the lemma is neither blank nor
 * {@link MorphyLemmatizer#UNKNOWN_LEMMA}; otherwise as written, or as the lemma of the
 * configured {@link Lemmatizer} when the lexicon does not know the written form. With a
 * {@link Layers#POS_TAGS} layer, a token's tag selects its one WordNet part of speech, mapped as
 * {@link MorphyLemmatizer} maps tags, and a tag without one, such as a determiner, leaves the
 * token out. Without tags every part of speech is tried, in {@link WordNetPOS} order. A token
 * whose lookup form holds only underscores and whitespace gets no senses.</p>
 *
 * <p>Each sense is one {@link #SENSES} annotation on the token's span, at most
 * {@code maxSenses} per part of speech in the lexicon's sense order. With a
 * {@link LexicalExpander}, each expansion of the token's lemma is one {@link #EXPANSIONS}
 * annotation on the token's span, in the expander's order.</p>
 *
 * <p>Instances are immutable and safe for concurrent use when the lexicon, lemmatizer and
 * expander are.</p>
 *
 * @since 3.0.0
 */
public final class WordNetAnnotator implements DocumentAnnotator {

  /** The WordNet senses of the tokens; each annotation covers one token. */
  public static final LayerKey<WordNetSense> SENSES =
      Layers.key("wordnet-senses", WordNetSense.class);

  /** The lexical expansions of the tokens; each annotation covers one token. */
  public static final LayerKey<LexicalExpander.Expansion> EXPANSIONS =
      Layers.key("lexical-expansions", LexicalExpander.Expansion.class);

  private final LexicalKnowledgeBase lexicon;
  private final Lemmatizer lemmatizer;
  private final LexicalExpander expander;
  private final int maxSenses;

  /**
   * Initializes the annotator from its builder.
   *
   * @param builder The validated configuration.
   */
  private WordNetAnnotator(Builder builder) {
    this.lexicon = builder.lexicon;
    this.lemmatizer = builder.lemmatizer;
    this.expander = builder.expander;
    this.maxSenses = builder.maxSenses;
  }

  /**
   * Starts a configuration over a lexicon.
   *
   * @param lexicon The lexicon senses are looked up in. Must not be {@code null}.
   * @return A builder with at most three senses per part of speech, no lemmatizer and no
   *         expander.
   * @throws IllegalArgumentException Thrown if {@code lexicon} is {@code null}.
   */
  public static Builder builder(LexicalKnowledgeBase lexicon) {
    return new Builder(lexicon);
  }

  /**
   * {@inheritDoc} Adds {@link #SENSES}, and {@link #EXPANSIONS} when an expander is configured.
   *
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null}, lacks
   *         {@link Layers#TOKENS}, or has a part-of-speech or lemma layer not aligned with the
   *         tokens.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, Layers.TOKENS);
    final List<Annotation<String>> tokens = document.get(Layers.TOKENS);
    final List<Annotation<String>> tags = optionalAligned(document, Layers.POS_TAGS);
    final List<Annotation<String>> lemmas = optionalAligned(document, LemmatizerAnnotator.LEMMAS);
    final List<Annotation<WordNetSense>> senses = new ArrayList<>();
    final List<Annotation<LexicalExpander.Expansion>> expansions = new ArrayList<>();
    for (int i = 0; i < tokens.size(); i++) {
      final String token = tokens.get(i).value();
      if (StringUtil.isUnicodeBlank(token)) {
        continue;
      }
      final List<WordNetPOS> poses;
      if (tags == null) {
        poses = List.of(WordNetPOS.values());
      } else {
        final WordNetPOS pos = PosTagMapping.wordNetPos(tags.get(i).value());
        if (pos == null) {
          continue;
        }
        poses = List.of(pos);
      }
      final Span span = tokens.get(i).span();
      final String documentLemma = lemmas == null ? null : lemmas.get(i).value();
      for (final WordNetPOS pos : poses) {
        final String lemma = LemmaFolding.fold(lemma(token, documentLemma, pos));
        if (lemma.isEmpty()) {
          // Underscores alone fold to nothing, which no lexicon holds.
          continue;
        }
        final List<Synset> synsets = lexicon.lookup(lemma, pos);
        for (int rank = 0; rank < Math.min(maxSenses, synsets.size()); rank++) {
          senses.add(new Annotation<>(span, new WordNetSense(lemma, pos, synsets.get(rank), rank)));
        }
        if (expander != null) {
          for (final LexicalExpander.Expansion expansion : expander.expand(lemma, pos)) {
            expansions.add(new Annotation<>(span, expansion));
          }
        }
      }
    }
    final Document withSenses = document.with(SENSES, senses);
    return expander == null ? withSenses : withSenses.with(EXPANSIONS, expansions);
  }

  /**
   * Chooses the form a token is looked up as for one part of speech.
   *
   * @param token The token as written.
   * @param documentLemma The token's lemma from the document, or {@code null}.
   * @param pos The part of speech.
   * @return The document lemma when usable, else the token when the lexicon knows it or no
   *         lemmatizer gives a lemma, else the lemmatizer's lemma.
   */
  private String lemma(String token, String documentLemma, WordNetPOS pos) {
    if (!StringUtil.isUnicodeBlank(documentLemma)
        && !MorphyLemmatizer.UNKNOWN_LEMMA.equals(documentLemma)) {
      return documentLemma;
    }
    if (lemmatizer == null || lexicon.contains(token, pos)) {
      return token;
    }
    final String[] lemmas = lemmatizer.lemmatize(new String[] {token}, new String[] {pos.name()});
    return lemmas.length == 0 || StringUtil.isUnicodeBlank(lemmas[0])
        || MorphyLemmatizer.UNKNOWN_LEMMA.equals(lemmas[0]) ? token : lemmas[0];
  }

  /**
   * Reads an optional layer that must align with the tokens when present.
   *
   * @param document The document.
   * @param layer The optional layer.
   * @return The layer, or {@code null} when the document does not have it.
   * @throws IllegalArgumentException Thrown if the layer is present but not aligned.
   */
  private static List<Annotation<String>> optionalAligned(Document document,
      LayerKey<String> layer) {
    if (!document.layers().contains(layer)) {
      return null;
    }
    DocumentAnnotators.requireAligned(document, Layers.TOKENS, layer);
    return document.get(layer);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return Set.of(Layers.TOKENS);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return expander == null ? Set.of(SENSES) : Set.of(SENSES, EXPANSIONS);
  }

  /**
   * {@return the simple class name, which names this annotator in pipeline messages}
   */
  @Override
  public String toString() {
    return getClass().getSimpleName();
  }

  /**
   * Configures a {@link WordNetAnnotator}.
   *
   * @since 3.0.0
   */
  public static final class Builder {

    /** The default number of senses per part of speech. */
    private static final int DEFAULT_MAX_SENSES = 3;

    private final LexicalKnowledgeBase lexicon;
    private Lemmatizer lemmatizer;
    private LexicalExpander expander;
    private int maxSenses = DEFAULT_MAX_SENSES;

    /**
     * Starts a configuration.
     *
     * @param lexicon The lexicon. Must not be {@code null}.
     * @throws IllegalArgumentException Thrown if {@code lexicon} is {@code null}.
     */
    private Builder(LexicalKnowledgeBase lexicon) {
      this.lexicon = ParamChecks.requireNonNullArg(lexicon, "lexicon");
    }

    /**
     * Sets the lemmatizer used for tokens without a document lemma that the lexicon does not
     * know as written. It is called with the {@link WordNetPOS} name as the tag, as
     * {@link LexicalExpander} calls it.
     *
     * @param lemmatizer The lemmatizer, such as a {@link MorphyLemmatizer}. Must not be
     *                   {@code null}.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code lemmatizer} is {@code null}.
     */
    public Builder lemmatizer(Lemmatizer lemmatizer) {
      this.lemmatizer = ParamChecks.requireNonNullArg(lemmatizer, "lemmatizer");
      return this;
    }

    /**
     * Sets the expander whose expansions of each token's lemma form the {@link #EXPANSIONS}
     * layer.
     *
     * @param expander The expander. Must not be {@code null}.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code expander} is {@code null}.
     */
    public Builder expander(LexicalExpander expander) {
      this.expander = ParamChecks.requireNonNullArg(expander, "expander");
      return this;
    }

    /**
     * Sets the most senses recorded per token and part of speech.
     *
     * @param maxSenses The cap. Must be positive.
     * @return This builder.
     * @throws IllegalArgumentException Thrown if {@code maxSenses} is not positive.
     */
    public Builder maxSenses(int maxSenses) {
      this.maxSenses = ParamChecks.requirePositive(maxSenses, "maxSenses");
      return this;
    }

    /**
     * {@return the annotator}
     */
    public WordNetAnnotator build() {
      return new WordNetAnnotator(this);
    }
  }
}
