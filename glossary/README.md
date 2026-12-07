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

# glossary

Optional OpenNLP components, published as `org.apache.opennlp.addons:glossary`.

Build and run the module tests from the repository root:

```sh
mvn -pl glossary -am verify -Dopennlp.forkCount=1
```

The add-on builds against the OpenNLP core version set in the root pom.

## What it does

- `AhoCorasickGlossaryMatcher` finds registered terms by their characters, at
  Unicode word boundaries, optionally ignoring case.
- `TermAnalyzingGlossaryMatcher` tokenizes and normalizes the text with a core
  `TermAnalyzer`, so a stemming analyzer matches `hot dogs` to `hot dog`.
- `TokenValueGlossaryMatcher` compares terms with the lemmas or stems of a
  document layer, so `computer mice` matches `computer mouse`.
- `CompositeGlossaryMatcher` combines matchers by priority, and
  `GlossaryAnnotator` writes the hits as the `glossary` document layer.
- `EnglishContractionCharSequenceNormalizer` expands English contractions
  before token matching, through `TextNormalizer.builder().with(...)`.
- `CsvGlossaryReader` and `TbxGlossaryReader` read glossaries from CSV or TSV
  files and TBX termbases.

Every match reports its span in the original text. The manual chapter
"Glossary Matching" in `opennlp-addons-docs` covers each of them.
