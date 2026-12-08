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

# Hierarchy annotator

`HierarchyAnnotator`, in the `geo` module and the `opennlp.geo` package, expands
every geocoded mention of a `Document` into the places that contain it, so a
neighbourhood expands to its borough, city, region and country:

- it reads the `GeocodeAnnotator.LOCATIONS` layer and adds
  `HierarchyAnnotator.CONTAINMENT`, one `ContainmentChain` per expanded mention on
  the mention's span, with the enclosing places nearest first and without the
  place itself;
- the chain comes from a `PlaceHierarchy`, such as a `ContainmentSpine` loaded
  from a tab-separated containment table or from Who's On First meta CSVs;
- the hierarchy is queried with one attribute of the resolved gazetteer entry,
  by default the Who's On First identifier, which the bundled gazetteer carries,
  or any other key given to the constructor; the value is passed exactly as
  stored;
- only the best candidate of a mention is looked up, and a mention whose best
  candidate has no join attribute or no ancestors gets no chain.

## Using it

```java
ContainmentSpine hierarchy = ContainmentSpine.builder()
    .addWofMeta(Path.of("wof-locality-latest.csv"))
    .addWofMeta(Path.of("wof-region-latest.csv"))
    .addWofMeta(Path.of("wof-country-latest.csv"))
    .build();

// withEntities carries Layers.ENTITIES, for example from a name finder
Document located = new GeocodeAnnotator(
    new PopulationPriorGeocoder(BundledGazetteer.getInstance())).annotate(withEntities);
Document expanded = new HierarchyAnnotator(hierarchy).annotate(located);
for (Annotation<ContainmentChain> chain : expanded.get(HierarchyAnnotator.CONTAINMENT)) {
  // chain.span() is the mention, chain.value().ancestors() its enclosing places
}

// join customer records on a customer hierarchy instead
HierarchyAnnotator customer = new HierarchyAnnotator(customerHierarchy, "customer:district");
```

No hierarchy data is bundled; the license of a supplied table stays with its
files.

## Documentation

The sections "Place hierarchies" and "Hierarchy annotator" of the
[Gazetteers and Geocoding](../opennlp-addons-docs/src/docbkx/geo.xml) chapter of
the add-ons manual describe the hierarchy and the annotator; the annotator's
examples are run by `HierarchyPipelineExampleTest`.

## Building

Build and test the module and the manual from the repository root:

```sh
mvn -pl geo,opennlp-addons-docs -am verify -Dopennlp.forkCount=1
```
