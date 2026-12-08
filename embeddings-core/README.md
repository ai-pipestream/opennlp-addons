<!--
Licensed to the Apache Software Foundation (ASF) under one or more
contributor license agreements. See the NOTICE file distributed with
this work for additional information regarding copyright ownership.
The ASF licenses this file to You under the Apache License, Version 2.0
(the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Apache OpenNLP Static Embeddings Add-on

This module embeds text with a static (non-contextual) embedding table in pure
Java, with no native library: it tokenizes the text, averages the table rows of
its tokens and optionally L2-normalizes the result. It loads the Model2Vec
release layout for WordPiece, Unigram and SentencePiece tokenizers, offers
cosine similarity, nearest-neighbor search and word analogies over the table,
and registers the `static` `TextEmbedderProvider`.

```java
StaticEmbeddingModel model = StaticEmbeddingModel.load(Path.of("/path/to/model-directory"));

float[] vector = model.embed("king");
double similarity = model.similarity("king", "queen");
List<Neighbor> neighbors = model.mostSimilar("king", 3);
List<Neighbor> analogy = model.analogy("man", "king", "woman", 1);
```

`StaticEmbeddingUsageExampleTest` runs this example. No model is bundled; the
table's own license applies to it. See the
[static embeddings manual](../opennlp-addons-docs/src/docbkx/embeddings.xml)
for the model directory layouts, pooling and the token limit, term tables,
neighbor search, the provider lookup, and the safetensors reader.
