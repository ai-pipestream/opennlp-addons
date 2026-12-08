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

# Place profiles

`PlaceProfiles` compares places by numeric measurements, such as population
density, median income or a transit score, instead of by their names or
coordinates. It loads a tab-separated table with one line per place,
standardizes each metric column to mean zero and unit population variance, and
scores two places by the cosine of their standardized profiles, so every metric
weighs the same whatever its unit.

```text
# fictional places: people per square km, median income, transit score
id	density	income	transit
metroville	12000	72000	8
harborview	11000	68000	9
suburb-glen	1800	85000	3
farmdale	120	46000	1
mill-city	9500	52000	7
```

```java
PlaceProfiles profiles = PlaceProfiles.load(Path.of("profiles.tsv"));
double score = profiles.similarity("metroville", "harborview");
// approximately 0.94217
List<PlaceProfiles.Neighbor> neighbors = profiles.mostSimilar("metroville", 4);
// harborview, mill-city, suburb-glen, farmdale
```

Scores are in `[-1, 1]`; a place scores exactly one against itself. Neighbors
with equal scores are ordered by identifier in code point order. The table is
strict UTF-8; identifiers and metric names may use any script and are matched
exactly as written. Values are finite decimal numbers with ASCII digits, and a
malformed line throws `InvalidFormatException` naming its line, and for a value
its column and metric.

No measurement data is bundled and no dependency is added; check the licenses
of the sources a table is built from.

The section
[Place profiles](../opennlp-addons-docs/src/docbkx/geo.xml) of the manual
chapter describes the table format and the scores in full. Its examples are run
by `PlaceProfilesUsageExampleTest`.

## Building

`PlaceProfiles` is part of `org.apache.opennlp.addons:geo`. Build and test the
module and its manual chapter from the repository root:

```sh
mvn -pl geo,opennlp-addons-docs -am verify -Dopennlp.forkCount=1
```
