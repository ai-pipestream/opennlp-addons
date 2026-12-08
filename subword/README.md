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

# Apache OpenNLP Subword Add-on

This module runs trained SentencePiece models in pure Java, with no native
library, through OpenNLP's `SubwordTokenizer` API. It supports unigram and BPE
models, user-defined symbols, byte fallback, and the normalizer stored in the
model, and gives each piece its span in the original text.

```java
SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(Path.of("spiece.model"));

for (SubwordPiece piece : tokenizer.encode("Subword pieces keep their original offsets.")) {
  System.out.println(piece.piece() + " -> id " + piece.id()
      + ", original text [" + piece.start() + ", " + piece.end() + ")");
}

int[] ids = tokenizer.encodeToIds("Ready for the embedding layer.");
```

`SentencePieceUsageExampleTest` runs this example. See the
[SentencePiece subword manual](../opennlp-addons-docs/src/docbkx/subword.xml) for
segmentation, normalization, offsets, model loading, the differences from the
reference library, serialization, and verification.
