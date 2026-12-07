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

# morfologik-fsa

Optional OpenNLP components, published as `org.apache.opennlp.addons:morfologik-fsa`.

Build and run the module tests from the repository root:

```sh
mvn -pl morfologik-fsa -am verify -Dopennlp.forkCount=1
```

The add-on builds against the OpenNLP core version set in the root pom.

## What it does

The module reads Morfologik FSA5 and CFSA2 automata without a third-party
dependency:

- `MorfologikDictionaryReader` expands a `.dict` and `.info` pair into a
  core `DictionaryLemmatizer`, and `PoliMorfDictionaryReader` does the same for
  tab-separated PoliMorf tables.
- `MorfologikDictionary` looks forms up in the automaton itself, so the heap
  does not grow with the number of entries, and `MorfologikLemmatizer`
  lemmatizes through it, with or without part-of-speech tags. Both are
  immutable and thread-safe.

The manual chapter "Morphological dictionary readers" in `opennlp-addons-docs`
covers each of them. No dictionary data is bundled.
