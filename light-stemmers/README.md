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

# light-stemmers

Light and minimal stemmers for eleven European languages, published as
`org.apache.opennlp.addons:light-stemmers`.

## What it does

The package `opennlp.tools.stemmer.light` holds stemmers that remove a short
list of inflectional endings without a dictionary, following published work
on information retrieval, mostly by Jacques Savoy:

| Language   | Light                    | Minimal                   |
|------------|--------------------------|---------------------------|
| English    |                          | `EnglishMinimalStemmer`   |
| Finnish    | `FinnishLightStemmer`    |                           |
| French     | `FrenchLightStemmer`     | `FrenchMinimalStemmer`    |
| German     | `GermanLightStemmer`     | `GermanMinimalStemmer`    |
| Hungarian  | `HungarianLightStemmer`  |                           |
| Italian    | `ItalianLightStemmer`    |                           |
| Norwegian  | `NorwegianLightStemmer`  | `NorwegianMinimalStemmer` |
| Portuguese | `PortugueseLightStemmer` |                           |
| Russian    | `RussianLightStemmer`    |                           |
| Spanish    | `SpanishLightStemmer`    | `SpanishMinimalStemmer`   |
| Swedish    | `SwedishLightStemmer`    | `SwedishMinimalStemmer`   |

A light stemmer removes the inflections of nouns and adjectives and some
derivational suffixes; a minimal stemmer removes fewer endings, mostly plurals.
The Norwegian stemmers handle Bokmål, Nynorsk or both, chosen with
`NorwegianVariety`.

```java
Stemmer stemmer = new GermanLightStemmer();
stemmer.stem("Häusern");                // "haus"
```

Each stemmer is immutable, thread-safe and a `StemmerFactory`. It takes a word
in any case and with composed or decomposed accents: it lower-cases the word
with `StringUtil.toLowerCase`, composes it to NFC and applies its rules to code
points, so every stem is lower case NFC.

`LightStemmerAnnotatorProvider` registers the stemmers with the core provider
SPI under the name `light-stemmer`. A pipeline configuration picks one with the
`algorithm` option, such as `german-light`, and for Norwegian the `variety`
option (`bokmaal`, `nynorsk` or `both`).

The manual chapter "Light and minimal stemmers" in `opennlp-addons-docs`
(`opennlp-addons-docs/src/docbkx/light-stemmers.xml`) describes the rules of
each language with examples, which `LightStemmerUsageExampleTest` checks.

## Building

Build and run the module tests from the repository root:

```sh
mvn -pl light-stemmers -am verify -Dopennlp.forkCount=1
```

The add-on builds against the OpenNLP core version set in the root pom. The
code is based on Apache Lucene's analysis-common module, and the stemming
rules of the Savoy algorithms are under the BSD license in `LICENSE`.
