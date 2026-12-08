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
import opennlp.tools.geo.AttributeValue;
import opennlp.tools.geo.ContainmentChain;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.geo.GeocodeAnnotator;
import opennlp.tools.geo.PlaceAncestor;
import opennlp.tools.geo.PlaceHierarchy;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * Expands each geocoded mention of a document into the places that contain it. The annotator
 * reads {@link GeocodeAnnotator#LOCATIONS} and adds {@link #CONTAINMENT}: one
 * {@link ContainmentChain} per expanded mention, on the mention's span, with the enclosing
 * places from the nearest outward. The chain comes from a {@link PlaceHierarchy}, queried with
 * the value of one attribute of the resolved {@link GazetteerEntry}, by default
 * {@link GazetteerEntry#ATTRIBUTE_KEY_WHOSONFIRST}. The value is passed exactly as stored.
 *
 * <p>Location rows are grouped by start and end offsets, whatever their span types, and only
 * the first row of a mention, its best candidate, is looked up. A missing join attribute or an
 * empty hierarchy result gives the mention no chain, even if a later candidate could be
 * expanded. A document without locations gets an empty containment layer.</p>
 *
 * <p>Every location row must cover the offsets of its resolution's mention. The whole input is
 * validated before the first hierarchy lookup, and an exception of the hierarchy reaches the
 * caller without a partial document.</p>
 *
 * <p>The annotator keeps no state between calls; concurrent calls are safe when the hierarchy
 * is.</p>
 *
 * @since 3.0.0
 */
public final class HierarchyAnnotator implements DocumentAnnotator {

  /**
   * The containment layer: one chain per expanded mention, on the mention's span, in the order
   * of the locations layer.
   */
  public static final LayerKey<ContainmentChain> CONTAINMENT =
      Layers.key("containment", ContainmentChain.class);

  private final PlaceHierarchy hierarchy;
  private final String attributeKey;

  /**
   * Initializes the annotator joining on the Who's On First attribute.
   *
   * @param hierarchy The place hierarchy. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code hierarchy} is {@code null}.
   */
  public HierarchyAnnotator(PlaceHierarchy hierarchy) {
    this(hierarchy, GazetteerEntry.ATTRIBUTE_KEY_WHOSONFIRST);
  }

  /**
   * Initializes the annotator joining on another gazetteer attribute.
   *
   * @param hierarchy The place hierarchy. Must not be {@code null}.
   * @param attributeKey The key of the gazetteer attribute holding the hierarchy identifier,
   *                     matched exactly. Must not be {@code null} or blank.
   * @throws IllegalArgumentException Thrown if {@code hierarchy} is {@code null} or
   *         {@code attributeKey} is {@code null} or blank.
   */
  public HierarchyAnnotator(PlaceHierarchy hierarchy, String attributeKey) {
    this.hierarchy = ParamChecks.requireNonNullArg(hierarchy, "hierarchy");
    this.attributeKey = ParamChecks.requireNonBlank(attributeKey, "attributeKey");
  }

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code document} is {@code null}, lacks the
   *         locations layer or already carries the containment layer, location and
   *         resolution offsets do not match, or the hierarchy returns a null list, a null
   *         ancestor or the queried place as an ancestor.
   */
  @Override
  public Document annotate(Document document) {
    DocumentAnnotators.requireLayers(document, GeocodeAnnotator.LOCATIONS);
    if (document.layers().contains(CONTAINMENT)) {
      throw new IllegalArgumentException("layer is already present: " + CONTAINMENT);
    }
    final List<Annotation<GeoResolution>> locations = document.get(GeocodeAnnotator.LOCATIONS);
    for (final Annotation<GeoResolution> location : locations) {
      final Span mention = location.value().mention();
      if (location.span().getStart() != mention.getStart()
          || location.span().getEnd() != mention.getEnd()) {
        throw new IllegalArgumentException("location span " + location.span()
            + " differs from its resolution's mention span " + mention);
      }
    }
    final List<Annotation<ContainmentChain>> chains = new ArrayList<>();
    // Untyped copies of the spans group the candidates of one mention whatever their types.
    final Set<Span> expanded = new HashSet<>();
    for (final Annotation<GeoResolution> location : locations) {
      if (!expanded.add(new Span(location.span().getStart(), location.span().getEnd()))) {
        continue;
      }
      final AttributeValue joinId =
          location.value().entry().attributes().get(attributeKey);
      if (joinId == null) {
        continue;
      }
      final List<PlaceAncestor> ancestors = hierarchy.ancestors(joinId.value());
      if (ancestors == null) {
        throw new IllegalArgumentException("hierarchy must not return null ancestors");
      }
      if (!ancestors.isEmpty()) {
        final ContainmentChain chain = new ContainmentChain(ancestors);
        for (final PlaceAncestor ancestor : chain.ancestors()) {
          if (joinId.value().equals(ancestor.id())) {
            throw new IllegalArgumentException("ancestors must exclude the queried place: "
                + joinId.value());
          }
        }
        chains.add(new Annotation<>(location.span(), chain));
      }
    }
    return document.with(CONTAINMENT, chains);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> requires() {
    return Set.of(GeocodeAnnotator.LOCATIONS);
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(CONTAINMENT);
  }
}
