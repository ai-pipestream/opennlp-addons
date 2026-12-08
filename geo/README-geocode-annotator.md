<!--
   Licensed to the Apache Software Foundation (ASF) under one or more
   contributor license agreements.  See the NOTICE file distributed with
   this work for additional information regarding copyright ownership.
   The ASF licenses this file to You under the Apache License, Version 2.0
   (the "License"); you may not use this file except in compliance with
   the License.  You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
-->

# Geocoding annotator

`GeocodeAnnotator`, in the `geo` module and the `opennlp.tools.geo` package,
resolves the location entities of a `Document` against a `Geocoder` and records
every resolution, with its gazetteer entry, coordinates and confidence, under
the `GeocodeAnnotator.LOCATIONS` layer:

- all mentions of a document go to the geocoder in one call, so a geocoder
  such as `SpatialCoherenceGeocoder` can use the other mentions as context;
- a span that several location entities cover is one mention;
- a mention the geocoder cannot resolve has no row, and a mention ranked
  against several candidates has one row per candidate, best first;
- entity type labels match without regard to case, `location` by default.

A gazetteer may list single letters as alternate names (`C` for Córdoba, `S`
for São Paulo), so a stray one-letter location from a tagger would resolve to
a large city. `GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS`
leaves such mentions out of the geocoder call, together with a single
compatibility form of an ASCII letter such as the fullwidth `Ｃ`; accented
letters such as `Å` and other scripts still reach the geocoder. The default,
`ALL`, passes each mention on.

## Using it

```java
Geocoder geocoder = new PopulationPriorGeocoder(BundledGazetteer.getInstance());

// withEntities carries Layers.ENTITIES, for example from a name finder
Document located = new GeocodeAnnotator(geocoder).annotate(withEntities);
for (Annotation<GeoResolution> location : located.get(GeocodeAnnotator.LOCATIONS)) {
  GazetteerEntry place = location.value().entry();
  // place.countryCode(), place.location(), location.value().confidence()
}

// keep stray single letters away from the geocoder
GeocodeAnnotator names = new GeocodeAnnotator(geocoder, Set.of("location"),
    GeocodeAnnotator.MentionPolicy.EXCLUDE_SINGLE_ASCII_LETTERS);
```

`DocumentRegionAnnotator` reads the locations layer and turns it into a ballot
of the countries a document is about, described in
[README-region-vote.md](README-region-vote.md).

## Documentation

The section "Geocoding annotator" of the
[Gazetteers and Geocoding](../opennlp-addons-docs/src/docbkx/geo.xml) chapter
of the add-ons manual describes the annotator; its examples are run by
`GeocodeAnnotatorUsageExampleTest`.

## Building

Build and test the module and the manual from the repository root:

```sh
mvn -pl geo,opennlp-addons-docs -am verify -Dopennlp.forkCount=1
```
