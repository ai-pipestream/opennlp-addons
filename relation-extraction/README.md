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

# Relation extraction

`RelationAnnotator` extracts typed relations between the entities of an OpenNLP
`Document` by matching `RelationPattern` rules against the dependency path between the
entities' head tokens, and records them in a typed relations layer. It is published as
`org.apache.opennlp.addons:relation-extraction` and reads the dependency layer that
`dependency-annotations` provides.

## Human definition

In "Acme Corp acquired Bolt in 2024." it finds that Acme Corp acquired Bolt and that the
acquisition of Bolt is dated 2024, given a rule for each: the buyer is the subject of
"acquired" and the company bought is its object. Each result keeps the positions of both
entities in the entity layer and a span over the original text.

## Implementation

- A `RelationPattern` names a relation type and a path such as `<nsubj >obj`: up from
  the subject's head token over `nsubj` to a pivot token, then down over `obj` to the
  object's head token. Optional constraints restrict the pivot's lowercased form (the
  trigger) and the subject and object entity types.
- The head of an entity is the first token overlapping it whose dependency head lies
  outside it. Every ordered entity pair is matched through the lowest common ancestor of
  the two heads, so entities in different sentences are never related.
- `RelationMention` is the value of each relation annotation: the relation type and the
  subject and object positions in the entity layer.
- `RelationEvaluator` scores a pattern set against documents with gold relations and
  reports precision, recall and F-measure through the core `FMeasure`.
- The annotator holds only immutable patterns and can be shared between threads.

The Relation Extraction chapter of the add-ons manual describes each feature, and its
code examples run in `RelationExtractionExampleTest` and
`FeedforwardRelationPipelineTest`.

## Build

From the repository root:

```sh
mvn -pl relation-extraction -am verify -Dopennlp.forkCount=1
```
