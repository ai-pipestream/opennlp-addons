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

package opennlp.tools.geo;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotators;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * Geocodes the location entities of a document: reads {@link Layers#ENTITIES} and
 * provides {@link #LOCATIONS}, one annotation per resolved mention carrying its full
 * {@link GeoResolution}, so the gazetteer entry, coordinates, and confidence stay
 * available to every downstream consumer.
 *
 * <p>All qualifying mentions are handed to the {@link Geocoder} in a single call, which
 * lets an implementation use co-occurring mentions to disambiguate. A mention the
 * geocoder cannot resolve simply has no annotation in the layer, and a mention the
 * geocoder ranks against several candidates gets one annotation per candidate, in the
 * geocoder's order, so the candidates of a mention stay ranked best first in the layer.</p>
 *
 * <p>The {@link Geocoder} contract binds every resolution's mention span to one of the
 * spans handed in. That is what lets a consumer match an annotation back to the entity it
 * came from by span, so a geocoder returning a span it was not given is rejected rather
 * than silently producing a layer nothing downstream can align.</p>
 *
 * <p>A {@link MentionPolicy} can keep mentions away from the geocoder before it runs. The
 * default passes every location mention on; {@link MentionPolicy#EXCLUDE_SINGLE_ASCII_LETTERS}
 * drops mentions of one ASCII letter, or of a compatibility form of one such as the
 * fullwidth {@code \uFF23}, which gazetteers may list as abbreviations, such as
 * {@code S} for S\u00E3o Paulo, and which a tagger tends to emit by mistake.</p>
 *
 * <p>The annotator holds no per-call state; it is safe to share between threads
 * whenever its geocoder honors the {@link Geocoder} thread-safety contract.</p>
 *
 * @since 3.0.0
 */
public final class GeocodeAnnotator implements DocumentAnnotator {

  /**
   * Resolved location mentions; each annotation covers one mention and carries its
   * {@link GeoResolution}.
   */
  public static final LayerKey<GeoResolution> LOCATIONS =
      Layers.key("locations", GeoResolution.class);

  /** Which location mentions reach the geocoder. */
  public enum MentionPolicy {
    /** Every location mention reaches the geocoder. */
    ALL,
    /**
     * A mention of exactly one ASCII letter, such as {@code C} or {@code s}, is dropped,
     * and so is a single compatibility variant whose NFKC form is such a letter, such as
     * the fullwidth {@code \uFF23} or the mathematical bold {@code \uD835\uDC12},
     * because the gazetteers match it like the letter. Longer mentions and other single
     * letters, such as {@code \u00C5} or {@code \u6771}, reach the geocoder.
     */
    EXCLUDE_SINGLE_ASCII_LETTERS
  }

  private final Geocoder geocoder;
  private final Set<String> locationTypes;
  private final MentionPolicy mentionPolicy;

  /**
   * Initializes the annotator for entities typed {@code location}.
   *
   * @param geocoder The geocoder resolving location mentions. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code geocoder} is {@code null}.
   */
  public GeocodeAnnotator(Geocoder geocoder) {
    this(geocoder, Set.of("location"));
  }

  /**
   * Initializes the annotator.
   *
   * @param geocoder The geocoder resolving location mentions. Must not be {@code null}.
   * @param locationTypes The entity type labels treated as locations, matched
   *                      case-insensitively. Must not be {@code null} or empty.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}, or if
   *         {@code locationTypes} is empty or contains a {@code null} or blank entry.
   */
  public GeocodeAnnotator(Geocoder geocoder, Set<String> locationTypes) {
    this(geocoder, locationTypes, MentionPolicy.ALL);
  }

  /**
   * Initializes the annotator with a mention policy.
   *
   * @param geocoder The geocoder resolving location mentions. Must not be {@code null}.
   * @param locationTypes The entity type labels treated as locations, matched
   *                      case-insensitively. Must not be {@code null} or empty.
   * @param mentionPolicy Which location mentions reach the geocoder. Must not be
   *                      {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}, or if
   *         {@code locationTypes} is empty or contains a {@code null} or blank entry.
   */
  public GeocodeAnnotator(Geocoder geocoder, Set<String> locationTypes,
      MentionPolicy mentionPolicy) {
    this.geocoder = ParamChecks.requireNonNullArg(geocoder, "geocoder");
    this.mentionPolicy = ParamChecks.requireNonNullArg(mentionPolicy, "mentionPolicy");
    ParamChecks.requireNonEmpty(locationTypes, "locationTypes");
    final Set<String> lowered = new HashSet<>(locationTypes.size());
    for (final String type : locationTypes) {
      lowered.add(StringUtil.toLowerCase(ParamChecks.requireNonBlank(type, "locationTypes entry")));
    }
    this.locationTypes = Set.copyOf(lowered);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Entities whose type is in the configured set, compared case-insensitively, and
   * that the {@link MentionPolicy} admits become the mention spans of one geocoder call,
   * in entity layer order, and every returned resolution becomes one annotation at its
   * mention's span. A span covered by several such entities is one mention, handed to
   * the geocoder once. A document without qualifying mentions gets an empty layer
   * without any geocoder call.</p>
   *
   * @param document The document to annotate. Must not be {@code null} and must carry
   *                 the {@link Layers#ENTITIES} layer, which may be empty. An absent
   *                 entity layer is a pipeline error rather than an entity-free
   *                 document, because a missing entity stage would otherwise silence
   *                 every location of every document.
   * @return A new {@link Document} with the {@link #LOCATIONS} layer added. Never
   *         {@code null}.
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null}, lacks
   *         the entity layer, or already carries the {@link #LOCATIONS} layer, in which
   *         cases the geocoder is not called, or if the geocoder returns a resolution
   *         whose mention span matches none of the spans it was given by character
   *         offsets.
   * @throws UncheckedIOException Thrown if the geocoder fails with an I/O error.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, Layers.ENTITIES);
    if (document.layers().contains(LOCATIONS)) {
      throw new IllegalArgumentException("layer is already present: " + LOCATIONS);
    }
    // Mentions are keyed by character offsets alone: entity spans carry a type, so two
    // labels on one stretch of text are one mention, and a geocoder rebuilding its result
    // spans without a type still refers to that mention, which is all the downstream
    // offset-keyed alignment uses.
    final Set<Long> given = new HashSet<>();
    final List<Span> mentions = new ArrayList<>();
    for (final Annotation<String> entity : document.get(Layers.ENTITIES)) {
      if (locationTypes.contains(StringUtil.toLowerCase(entity.value()))
          && admitted(document.text(), entity.span())
          && given.add(spanKey(entity.span()))) {
        mentions.add(entity.span());
      }
    }
    final List<Annotation<GeoResolution>> resolved = new ArrayList<>();
    if (!mentions.isEmpty()) {
      final List<GeoResolution> resolutions;
      try {
        resolutions = geocoder.resolve(document.text(), mentions);
      } catch (IOException e) {
        throw new UncheckedIOException("geocoding failed", e);
      }
      for (final GeoResolution resolution : resolutions) {
        if (!given.contains(spanKey(resolution.mention()))) {
          throw new IllegalArgumentException("geocoder resolved the mention span "
              + resolution.mention() + ", which is not one of the given mentions");
        }
        resolved.add(new Annotation<>(resolution.mention(), resolution));
      }
    }
    return document.with(LOCATIONS, resolved);
  }

  /**
   * Applies the mention policy to one location mention. A mention of one code point is
   * compared in its NFKC form, the form the gazetteers match names in, so compatibility
   * variants of an ASCII letter count as that letter.
   *
   * @param text The document text.
   * @param mention The mention span.
   * @return {@code true} if the mention reaches the geocoder.
   */
  private boolean admitted(CharSequence text, Span mention) {
    if (mentionPolicy == MentionPolicy.ALL
        || Character.codePointCount(text, mention.getStart(), mention.getEnd()) != 1) {
      return true;
    }
    final String letter = Normalizer.normalize(
        mention.getCoveredText(text), Normalizer.Form.NFKC);
    // ASCII by the contract of the policy, which names the Basic Latin letters
    return letter.length() != 1 || letter.charAt(0) >= 0x80
        || !Character.isLetter(letter.charAt(0));
  }

  /**
   * Collapses a span to its offsets, so typed and untyped spans match by position. It is
   * the key under which a consumer of {@link #LOCATIONS} aligns an annotation of the
   * layer with the entity it was resolved from.
   *
   * @param span The span to key. Must not be {@code null}.
   * @return The start and end offsets packed into one value.
   */
  static long spanKey(Span span) {
    return ((long) span.getStart() << 32) | span.getEnd();
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return Set.of(Layers.ENTITIES);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(LOCATIONS);
  }
}
