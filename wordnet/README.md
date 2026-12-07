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

# wordnet

Optional OpenNLP components, published as `org.apache.opennlp.addons:wordnet`.

Build and run the module tests from the repository root:

```sh
mvn -pl wordnet -am verify -Dopennlp.forkCount=1
```

The add-on builds against the OpenNLP core version set in the root pom.

## What it does

- `WnLmfReader` reads a Global WordNet Association WN-LMF XML document, such
  as Open English WordNet, into a core `LexicalKnowledgeBase`. A document with
  several lexicons reads as a `WnLmfResource`, one `WnLmfLexicon` each, with
  its `Requires` declarations as `WnLmfDependency` records.
- `WnLmfReader` also composes a WN-LMF `LexiconExtension` with its base
  lexicon. The application supplies the base through a `WnLmfResolver`, and
  the extension adds entries, senses, synsets, and relations without
  replacing base content.
- `WndbReader` reads a Princeton WordNet database directory (`index.noun`,
  `data.noun` and the pairs for the other parts of speech).
- `MorphyLemmatizer` lemmatizes tokens as WordNet's Morphy does: the
  exception lists from `MorphyExceptions` first, then the detachment rules,
  with every candidate checked against the lexicon. Collocations such as
  `attorneys general` and nouns such as `spoonsful` lemmatize too.
- `LexicalExpander` turns a term into weighted synonyms, hypernyms, and
  optionally hyponyms for query or index expansion.
- `SynsetSimilarity` scores two synsets by path, Wu-Palmer, and
  Leacock-Chodorow similarity on the hypernym graph.
- `HypernymTyper` types a noun by the nearest registered anchor among its
  hypernyms, so `chemist` types as `person`.
- `WordNetAnnotator` adds the senses of each token, and optionally their
  expansions, to a document as the `wordnet-senses` and
  `lexical-expansions` layers.

Both readers return an immutable knowledge base that is safe for concurrent
use. The manual chapter "WordNet" in `opennlp-addons-docs` covers loading,
extensions, lookup, relations, Morphy, expansion, similarity, typing, and the
annotator.
