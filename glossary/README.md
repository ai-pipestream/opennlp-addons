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

Finds the terms of a glossary in text. A glossary maps surface forms, such as
`New York City` or `NYC`, to stable identifiers. Every hit reports the
identifier, the registered term, and the span it covers in the original text,
even when the text was normalized before matching. The module is published as
`org.apache.opennlp.addons:glossary` and needs no model files.

## What it does

- `AhoCorasickGlossaryMatcher` finds registered terms by their characters, at
  Unicode word boundaries, optionally ignoring case or after an offset-aware
  normalizer such as umlaut expansion, full case folding, or whitespace collapse.
- `TermAnalyzingGlossaryMatcher` tokenizes and normalizes the text with a core
  `TermAnalyzer`, so a stemming analyzer matches `hot dogs` to `hot dog`.
- `TokenValueGlossaryMatcher` compares terms with the lemmas or stems of a
  document layer, so `computer mice` matches `computer mouse`.
- `CompositeGlossaryMatcher` combines matchers by priority, and
  `GlossaryAnnotator` writes the hits as the `glossary` document layer.
- `EnglishContractionCharSequenceNormalizer` expands English contractions
  before token matching, through `TextNormalizer.builder().with(...)`.
- `CsvGlossaryReader` and `TbxGlossaryReader` read glossaries from CSV or TSV
  files and TBX 2 or TBX 3 termbases, and report malformed input with its line.

Case comparison and word boundaries work on Unicode code points. Ignoring case
equates every lowercase form of a capital letter, such as Greek final and medial
sigma, without locale rules. Word boundaries follow UAX #29, which gives
character boundaries in Chinese and Japanese text and approximate ones in Thai,
Lao, Khmer, and Myanmar.

## Documentation

The chapter [Glossary Matching](../opennlp-addons-docs/src/docbkx/glossary.xml)
of the add-ons manual explains each feature with an example. Every example is
checked by a test the chapter names, such as `GlossaryUsageExampleTest` and
`GlossaryLoadingExampleTest`.

## Building

The module needs JDK 21 and Maven 3.9.6 or later. Build it and run its tests
from the repository root:

```sh
mvn -pl glossary -am verify -Dopennlp.forkCount=1
```

Add `opennlp-addons-docs` to `-pl` to build the manual in HTML and PDF as
well. The add-on builds against the OpenNLP core version set in the root pom.
