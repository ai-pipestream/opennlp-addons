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

/**
 * The gazetteer and geocoding contracts: {@link opennlp.tools.geo.Gazetteer} looks place records
 * up by name, identifier and region, {@link opennlp.tools.geo.Geocoder} resolves location
 * mentions of a document to records, and {@link opennlp.tools.geo.PlaceHierarchy} reports the
 * places enclosing a place. The records are {@link opennlp.tools.geo.GazetteerEntry} values with
 * {@link opennlp.tools.geo.GeoPoint} locations, optional {@link opennlp.tools.geo.GeoBoundingBox}
 * extents and provenance-tagged {@link opennlp.tools.geo.AttributeValue} extras.
 * {@link opennlp.tools.geo.DocumentRegionAnnotator} turns the location entities of a
 * document into a ballot of {@link opennlp.tools.geo.RegionVote} rows, the countries the
 * document is about. A {@link opennlp.tools.geo.ContainmentChain} lists the
 * {@link opennlp.tools.geo.PlaceAncestor} places enclosing a resolved mention. The gazetteer,
 * geocoder and hierarchy implementations, and the annotator adding containment chains to a
 * document, are in {@code opennlp.geo}.
 *
 * <p>{@link opennlp.tools.geo.Gazetteer#lookupFuzzy(CharSequence, FuzzyMetric, double, int)}
 * finds misspelled or variant names: a {@link opennlp.tools.geo.FuzzyMetric} scores the folded
 * query against the folded names by code point, and each result is a
 * {@link opennlp.tools.geo.GazetteerMatch} with its similarity.</p>
 */
package opennlp.tools.geo;
