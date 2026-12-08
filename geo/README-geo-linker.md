<!--
Licensed to the Apache Software Foundation (ASF) under one or more
contributor license agreements. See the NOTICE file distributed with
this work for additional information regarding copyright ownership.
The ASF licenses this file to You under the Apache License, Version 2.0
(the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Geographic entity linker

`GeoEntityLinker` is a `Geocoder` that resolves the location mentions of a text
to gazetteer entries and picks, for an ambiguous name, the place the rest of the
document points to rather than the largest namesake. It ranks each mention's
candidates by five scores:

- the similarity of the mention to the candidate's closest name, so a
  misspelled mention still finds its place;
- the closeness of the candidate to the other mentions' candidates, by shared
  Geohash prefix and great-circle distance;
- English country names and flag emoji near the mention, and the countries of
  the other mentions' candidates;
- the names of the regions that contain the candidate, near the mention or among
  the other mentions' candidates;
- the candidate's log population relative to the most populous candidate.

`LinkerWeights` combines them, 0.30, 0.20, 0.20, 0.15 and 0.15 by default.
Country and region evidence weighs `1 / (1 + gap / 250)` for a gap counted in
code points. A score without evidence is 0.5, so a lone mention keeps the
population favorite, and mentions with the same folded name or the same several
candidates, as a misspelled repeat has, are no evidence for each other. Names
are matched over the words of the text as the gazetteers fold
them, so a region name with an apostrophe, a name before a possessive or a
hyphen, and a region name in a Japanese sentence are all found; a name inside a
longer mention, such as Mexico in New Mexico, is not evidence.

```java
Gazetteer gazetteer = BundledGazetteer.getInstance();
GeoEntityLinker linker = GeoEntityLinker.builder(gazetteer).maxCandidates(3).build();
String text = "Officials met in Springfield, Illinois after stops in Decatur and Chicago.";
List<Span> mentions = List.of(new Span(17, 28), new Span(54, 61), new Span(66, 73));

List<GeoResolution> best = linker.resolve(text, mentions);
// Springfield, Illinois; the population prior alone picks Massachusetts
List<List<LinkedCandidate>> ranked = linker.link(text, mentions);
// up to three candidates per mention, best first, each with its five scores
```

`resolve` returns each mention's best candidate with its combined score as the
confidence, so the linker serves `GeocodeAnnotator` like any geocoder. `link`
returns the ranked candidates with every score.

## Fuzzy lookup

`Gazetteer.lookupFuzzy(name, metric, minSimilarity, limit)` finds names within
a `FuzzyMetric` similarity of the query after the usual folding. The metrics,
normalized Levenshtein, Jaro-Winkler and their mean, compare code points, so a
supplementary character counts once. The bundled, in-memory, user, GeoNames and
Overture gazetteers search near names of a similar length; `OverlayGazetteer`
applies its suppressions and additions to the result. A gazetteer that does not
override the method finds exact names only.

```java
List<GazetteerMatch> matches = BundledGazetteer.getInstance()
    .lookupFuzzy("Londn", FuzzyMetric.COMBINED, 0.8, 3);
// three Londons at similarity 0.9: England, Ontario, Kentucky
```

## Documentation and build

The sections "Fuzzy lookup" and "Entity linker" of the manual chapter
[Gazetteers and Geocoding](../opennlp-addons-docs/src/docbkx/geo.xml) describe
both features in full; `FuzzyLookupUsageExampleTest` and
`GeoEntityLinkerUsageExampleTest` run their examples. Build and test from the
repository root:

```sh
mvn -pl geo,opennlp-addons-docs -am verify -Dopennlp.forkCount=1
```
