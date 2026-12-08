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

# Document region voting

`DocumentRegionAnnotator`, in the `geo` module and the `opennlp.tools.geo`
package, derives the countries a document is about from its location entities:

- every location mention is geocoded and votes for the country of its gazetteer
  entry, weighted by the resolution confidence;
- a mention that is an English country name, such as `Mexico`, votes for that
  country with a weight of 0.95, matched by the Unicode folding rule of the
  gazetteers, so `COTE D'IVOIRE` counts for Côte d'Ivoire;
- when the geocoder places a country name in another country, as it places the
  US state of Georgia, the geocoder wins.

The result is `DocumentRegionAnnotator.REGIONS`, a document-scoped layer of
`RegionVote` rows: country codes with shares that sum to one, ranked by share.
`DocumentRegionAnnotator.winner(ballot, minMargin)` elects the top country only
when it leads the runner-up by at least the margin.

`RegionAwareMoneyAnnotator`, in the `numeric` module, reads the ballot and
resolves ambiguous currency signs for the winning country: `$8` in a document
about Guadalajara is 8 MXN, and a document from France reads `3,50 €` with the
decimal comma.

## Using it

```java
Geocoder geocoder = new PopulationPriorGeocoder(BundledGazetteer.getInstance());

// withEntities carries Layers.ENTITIES, for example from a name finder
Document regions = new DocumentRegionAnnotator(geocoder).annotate(withEntities);
List<Annotation<RegionVote>> ballot = regions.get(DocumentRegionAnnotator.REGIONS);
Optional<RegionVote> country = DocumentRegionAnnotator.winner(ballot, 0.25);

// numeric module: money in the currency of the winning country
Document withMoney = new RegionAwareMoneyAnnotator(0.25).annotate(regions);
```

## Documentation

The [Gazetteers and Geocoding](../opennlp-addons-docs/src/docbkx/geo.xml)
chapter of the add-ons manual describes the ballot in its sections "Region
ballot" and "Electing a winner", and the
[Numeric Extraction](../opennlp-addons-docs/src/docbkx/numeric.xml) chapter
describes the money annotator in "Currency signs from the region ballot". Each
example of those sections is run by the test the section names.

## Building

Build and test both modules and the manual from the repository root:

```sh
mvn -pl geo,numeric,opennlp-addons-docs -am verify -Dopennlp.forkCount=1
```

`numeric` depends on `geo`; `geo` does not depend on `numeric`.
