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

# predicate-annotators

Pipeline steps for OpenNLP documents that take a predicate, published as
`org.apache.opennlp.addons:predicate-annotators`. Both classes are `DocumentAnnotator`
implementations in `opennlp.tools.document.predicate`.

- `ConditionalAnnotator` runs a step only when a condition over the document holds and
  otherwise adds the step's layers empty, or chooses between two steps that provide the
  same layers.
- `FilterAnnotator` writes the annotations of one layer that pass a predicate to a second
  layer of the same scope and leaves the source layer unchanged. The predicate can also
  read the document.
- `requiring(...)` on either class declares the other layers a predicate reads, so a
  pipeline orders their producers first and a document without one of them is rejected
  before the predicate runs.

The chapter "Conditional and filter annotators" of the add-ons manual describes each
feature. Its code examples run in `PredicateManualExampleTest`, and
`PredicateAnnotatorsTest` covers the edge cases and the argument checks.

Build and run the module tests from the repository root:

```sh
mvn -pl predicate-annotators -am verify -Dopennlp.forkCount=1
```

The module depends on `opennlp-api` and `opennlp-runtime` at the core version set by
`opennlp.version` in the root POM.
