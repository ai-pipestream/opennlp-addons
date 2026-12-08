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

Optional OpenNLP components, published as `org.apache.opennlp.addons:light-stemmers`.

Build and run the module tests from the repository root:

```sh
mvn -pl light-stemmers -am verify -Dopennlp.forkCount=1
```

The add-on builds against the OpenNLP core version set in the root pom.

## What it does

The package `opennlp.tools.stemmer.light` holds light and minimal stemmers for
English, Finnish, French, German, Hungarian, Italian, Norwegian, Portuguese,
Russian, Spanish and Swedish, based on the algorithms in Apache Lucene's
analysis-common module. Each stemmer is immutable, thread-safe and a
`StemmerFactory`. A word may use any case and composed or decomposed accents;
each stemmer lower-cases it and composes it to NFC first.

`LightStemmerAnnotatorProvider` registers them with the core provider SPI under
the name `light-stemmer`, so a pipeline configuration can pick one by its
`algorithm` option, such as `german-light`. The manual chapter "Light and
minimal stemmers" in `opennlp-addons-docs` covers both.
