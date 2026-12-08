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
 * Gazetteer, geocoder and place hierarchy implementations of the {@link opennlp.tools.geo}
 * contracts. {@link opennlp.geo.ContainmentSpine} is the place hierarchy over user-supplied
 * tables, and {@link opennlp.geo.HierarchyAnnotator} expands the geocoded mentions of a document
 * into the places that contain them.
 *
 * <p>The gazetteers of this package, {@link opennlp.geo.BundledGazetteer},
 * {@link opennlp.geo.InMemoryGazetteer}, {@link opennlp.geo.UserGazetteer},
 * {@link opennlp.geo.GeoNamesGazetteer} and {@link opennlp.geo.OvertureGazetteer}, share one
 * name matching rule, which {@link opennlp.geo.Suppression} rules follow too. A name and a query
 * match when their folded keys are equal. The key is made of the
 * <a href="https://unicode.org/reports/tr29/">UAX&#160;#29</a> word tokens of the text, joined
 * by one space, so whitespace of any kind, line breaks, hyphens and other punctuation between
 * words do not matter. Each token is normalized to
 * <a href="https://unicode.org/reports/tr15/">NFKC</a>, so ligatures and fullwidth or halfwidth
 * forms match their plain letters; full case folded as the Unicode Standard defines it, without
 * a locale, so {@code STRASSE} matches {@code Straße}; accent folded for the Latin, Greek and
 * Cyrillic scripts, so {@code Sao Paulo} matches {@code São Paulo} while marks that are part of
 * other scripts stay; typographic and modifier apostrophes become the ASCII apostrophe; and
 * invisible format characters such as a soft hyphen are removed. A name without any word token,
 * for example one made of punctuation only, can never match.</p>
 *
 * <p>The gazetteers rank the candidates of one name by population descending. On equal
 * populations {@code CITY} comes before {@code ADMIN} before {@code POI} before any other or no
 * feature class, and then source and record id in lexical order decide, so the order is total
 * and does not depend on input order. The representative of a region, the answer of
 * {@code byRegion}, is the first entry of that country in the same order. Record ids are
 * matched exactly, without folding.</p>
 *
 * <p>The table loaders read UTF-8 strictly and ignore a leading byte order mark. Blank lines are
 * skipped, and so are lines starting with {@code #} in the formats that allow comments. A
 * malformed row fails the load with an {@link opennlp.tools.util.InvalidFormatException} whose
 * message names the line.</p>
 *
 * <p>{@link opennlp.geo.GeoEntityLinker} is a geocoder that ranks the candidates of each
 * mention by name similarity, closeness to the other mentions, the country and region names
 * near the mention, and population. It finds misspelled names through the fuzzy lookup the
 * gazetteers of this package implement.</p>
 */
package opennlp.geo;
