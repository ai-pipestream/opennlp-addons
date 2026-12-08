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

# symbol-joiner

Optional OpenNLP components, published as `org.apache.opennlp.addons:symbol-joiner`.

Build and run the module tests from the repository root:

```sh
mvn -pl symbol-joiner -am verify -Dopennlp.forkCount=1
```

The module builds against core `3.0.1-SNAPSHOT`. Use exact versions when consuming
snapshots; Maven version ranges may select branch snapshots ahead of releases.

## Contents

The classes are in the package `opennlp.tools.symboljoiner`:

- `SymbolJoinerCharSequenceNormalizer` replaces an input that is exactly one supported
  symbol, such as `&` or `™`, with a fixed English word, such as `and` or `trademark`.
  The fullwidth and small forms of `&`, `+`, `@` and `%`, and a symbol followed by the
  presentation selector U+FE0E or U+FE0F (as emoji keyboards write `©`, `®` and `™`),
  map to the same words. Any other input is returned unchanged.
- `StandaloneSymbolCharSequenceNormalizer` applies the same table to running text: a
  symbol with Unicode whitespace or the edge of the text on both sides becomes its word,
  so `Dungeons & Dragons` becomes `Dungeons and Dragons` while `R&D` and `100%` stay. It
  is an `OffsetAwareNormalizer`, so it runs in `TextNormalizer.builder().buildAligned()`
  and each word maps back to its symbol.
- `SymbolSequenceTokenizer` wraps a tokenizer and joins touching tokens that spell a
  listed sequence, longest first from the left, such as `C++`, `C#`, `.NET`, `->`,
  `R&D`, `I/O` and `UTF-8`. It takes the default table or a custom one, and
  `join(CharSequence, Span[])` joins spans from any source.

The manual chapter "Symbol joiner" describes each of them, and
`SymbolJoinerManualExampleTest` runs its examples.
