<!--
Licensed to the Apache Software Foundation (ASF) under one or more
contributor license agreements. See the NOTICE file distributed with
this work for additional information regarding copyright ownership.
The ASF licenses this file to You under the Apache License, Version 2.0
(the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# geo

Gazetteers and geocoding for OpenNLP, published as `org.apache.opennlp.addons:geo`.

A gazetteer maps place names to place records. The module provides:

- the `Gazetteer` contract and its records (`GazetteerEntry`, `GeoPoint`,
  `GeoBoundingBox`, `AttributeValue`) in `opennlp.tools.geo`;
- `BundledGazetteer`, over a public-domain table of 7,342 populated places derived
  from Natural Earth and shipped in the jar, so lookup works with no download;
- readers for GeoNames extracts, Overture division tables and user-authored
  tab-separated files, and `InMemoryGazetteer` for records held by the caller;
- `OverlayGazetteer`, which adds records to a base gazetteer and suppresses or
  replaces base records;
- `PopulationPriorGeocoder` and `SpatialCoherenceGeocoder`, which resolve location
  mentions in a text to gazetteer entries;
- `GeoEntityLinker`, a geocoder that weighs name similarity, the other mentions,
  and country and region names near each mention, over the fuzzy lookup that
  finds misspelled names, described in
  [README-geo-linker.md](README-geo-linker.md);
- `ContainmentSpine`, a place hierarchy over user-supplied tables;
- `GeocodeAnnotator`, which geocodes the location entities of a document into a
  locations layer, described in
  [README-geocode-annotator.md](README-geocode-annotator.md);
- `DocumentRegionAnnotator`, which turns the geocoded locations of a document into
  a ballot of the countries it is about, described in
  [README-region-vote.md](README-region-vote.md);
- `HierarchyAnnotator`, which expands each geocoded location into the places that
  contain it through a place hierarchy, described in
  [README-hierarchy-annotator.md](README-hierarchy-annotator.md).
- `PlaceProfiles`, which compares places by a user-supplied table of numeric
  measurements, such as population density or income, described in
  [README-place-profiles.md](README-place-profiles.md).

Every gazetteer matches names by one Unicode rule: NFKC, full case folding without
a locale, accent folding, typographic apostrophes and invisible characters
normalized, so `SÃO PAULO`, `Sao Paulo` and `São Paulo` find the same record. Table
readers read strict UTF-8, skip a byte order mark and report a malformed row with
its line number.

## Using it

```java
Gazetteer gazetteer = BundledGazetteer.getInstance();
GazetteerEntry zurich = gazetteer.lookup("Zürich").get(0);
// zurich.name() = "Zurich", zurich.countryCode() = "CH"
```

The manual chapter
[Gazetteers and Geocoding](../opennlp-addons-docs/src/docbkx/geo.xml) documents
every feature with an example; each example is run by the test the chapter names.
[`dev/README-gazetteer-data.md`](../dev/README-gazetteer-data.md) describes where
the gazetteer data comes from, its licenses, and how to regenerate the bundled
table.

## Building

Build and test the module and its manual chapter from the repository root:

```sh
mvn -pl geo,opennlp-addons-docs -am verify -Dopennlp.forkCount=1
```

The module needs JDK 21 and builds against the core `opennlp-api` and
`opennlp-runtime` artifacts of the version set in the root `pom.xml`. Jackson and
DuckDB are test-scoped: they serve the data generators only and are not runtime
dependencies.
