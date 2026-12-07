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

`GeoEntityLinker` is a `Geocoder` that ranks each location mention's candidates
by five scores and picks the place the rest of the document points to:

- the similarity of the mention to the candidate's closest name, so a
  misspelled mention still finds its place;
- the closeness of the candidate to the other mentions' candidates, by shared
  Geohash prefix and great-circle distance;
- English country names and flag emoji near the mention, and the countries of
  the other mentions' candidates;
- the names of the regions that contain the candidate, near the mention or
  among the other mentions' candidates;
- the candidate's log population relative to the most populous candidate.

`LinkerWeights` combines them, 0.30, 0.20, 0.20, 0.15 and 0.15 by default.
Evidence weighs `1 / (1 + gap / 250)` for a gap in characters. A score without
evidence is 0.5, so a lone mention keeps the population favorite, and mentions
with the same normalized name do not count as evidence for each other.

```java
GeoEntityLinker linker = GeoEntityLinker.builder(gazetteer).maxCandidates(3).build();
List<GeoResolution> best = linker.resolve(text, mentions);
List<List<LinkedCandidate>> ranked = linker.link(text, mentions);
```

`resolve` returns each mention's best candidate with its combined score as the
confidence. `link` returns up to `maxCandidates` ranked candidates per mention
with every score. The linker serves `GeocodeAnnotator` like any geocoder.

## Fuzzy lookup

`Gazetteer.lookupFuzzy(name, metric, minSimilarity, limit)` finds names within
a `FuzzyMetric` similarity of the query after the usual folding. The bundled,
in-memory, user, GeoNames and Overture gazetteers search near names of similar
length; `OverlayGazetteer` applies its suppressions and additions to the
result. A gazetteer that does not override the method finds exact names only.
