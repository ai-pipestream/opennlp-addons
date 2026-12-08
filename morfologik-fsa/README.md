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

OpenNLP lemmatizers backed by morphological dictionaries compiled by
[Morfologik](https://github.com/morfologik/morfologik-stemming) and by
tab-separated PoliMorf tables. The module reads the FSA5 and CFSA2 automaton
formats itself and adds no third-party dependency. It is published as
`org.apache.opennlp.addons:morfologik-fsa`, in the package
`opennlp.morfologik.fsa`.

## What it does

- `MorfologikDictionary` looks forms up in a `.dict` automaton with its `.info`
  metadata, so the heap holds the automaton bytes and nothing per entry, and
  `MorfologikLemmatizer` lemmatizes through it, with or without part-of-speech
  tags. Tokens are tried as written, lower-cased, with a title-case first code
  point, and composed to NFC.
- `MorfologikDictionaryReader` expands a `.dict` file, with its `.info`
  metadata or with an explicit separator, encoder and charset, into a core
  `DictionaryLemmatizer`.
- `PoliMorfDictionaryReader` reads a `surfaceForm<TAB>lemma<TAB>tag` table into
  a `DictionaryLemmatizer`.
- `FsaSequenceReader`, `FSA5Reader` and `CFSA2Reader` list the byte sequences
  of an automaton, all of them or those after a prefix.

The readers decode the `NONE`, `SUFFIX`, `PREFIX` and `INFIX` base-form
encoders, apply `fsa.dict.input-conversion`, and read dictionaries in any
charset in which the separator is one byte. Malformed automata, metadata,
entries and tables cause `InvalidFormatException`. No dictionary data is
bundled.

```java
// dict is a .dict automaton stream, info is its .info metadata stream
MorfologikLemmatizer lemmatizer =
    new MorfologikLemmatizer(MorfologikDictionary.read(dict, info));

lemmatizer.lemmatize(new String[] {"Mice"}, new String[] {"NN"});  // ["mouse"]
lemmatizer.lemmas("axes");                                         // ["axe", "axis"]
```

## Documentation

The chapter "Morphological dictionary readers" of the add-ons manual,
[`opennlp-addons-docs/src/docbkx/morfologik-fsa.xml`](../opennlp-addons-docs/src/docbkx/morfologik-fsa.xml),
covers each class with an example. The `*UsageExampleTest` classes in
`src/test/java` check every example of the chapter.

## Build

From the repository root, build and test the module:

```sh
mvn -pl morfologik-fsa -am verify -Dopennlp.forkCount=1
```

Add `opennlp-addons-docs` to `-pl` to build the manual as well. The module
builds against the OpenNLP core version set in the root `pom.xml`.
