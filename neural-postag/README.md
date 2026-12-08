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

# neural-postag

Neural part-of-speech taggers for Apache OpenNLP, published as
`org.apache.opennlp.addons:neural-postag`.

The feedforward tagger is a small neural network over word, suffix, word shape and
previous-tag features. It implements the core `POSTagger` interface, trains and tags
with plain array arithmetic inside the JVM, and needs no native runtime.

```java
FeedforwardPOSModel model = FeedforwardPOSTrainer.train(
    sampleStream, FeedforwardPOSTrainer.Settings.defaults());
FeedforwardPOSTagger tagger = new FeedforwardPOSTagger(model);
String[] tags = tagger.tag(new String[] {"the", "cat", "barks"});

try (OutputStream out = Files.newOutputStream(Path.of("pos-feedforward.bin"))) {
  model.serialize(out);
}
FeedforwardPOSModel loaded = FeedforwardPOSModel.load(Path.of("pos-feedforward.bin"));
```

| Class | Purpose |
| --- | --- |
| `FeedforwardPOSTrainer` | Trains a model from `POSSample`s; `Settings` holds the hyperparameters and their defaults. |
| `FeedforwardPOSModel` | The trained weights; saves and loads the versioned `ONLP-FFPT` binary format. |
| `FeedforwardPOSTagger` | Tags sentences greedily from left to right; `topKSequences` reports the tag probabilities. |

The BiLSTM tagger scores each token from the whole sentence: a character BiLSTM and a
learned word embedding describe each word, a word-level BiLSTM with one or two layers
encodes the sentence, and a linear layer, or an optional CRF layer with Viterbi
decoding, picks the tags. It also trains and tags inside the JVM. Training can add
auxiliary tag columns, and the same samples and settings, worker count included, give
a byte-identical model.

```java
BilstmPOSModel model = BilstmPOSTrainer.train(
    sampleStream, BilstmPOSTrainer.Settings.defaults());
BilstmPOSTagger tagger = new BilstmPOSTagger(model);
String[] tags = tagger.tag(new String[] {"the", "cat", "barks"});

model.serialize(Path.of("pos-bilstm.bin"));
BilstmPOSModel loaded = BilstmPOSModel.load(Path.of("pos-bilstm.bin"));
```

| Class | Purpose |
| --- | --- |
| `BilstmPOSTrainer` | Trains a model from `POSSample`s, or from `MultiTaskSample`s with auxiliary columns; `Settings` holds the hyperparameters and their defaults. |
| `BilstmPOSModel` | The trained weights; saves and loads the versioned `ONLP-BLPT` binary format. |
| `BilstmPOSTagger` | Tags sentences; `topKSequences` reports the tag probabilities. |

Both trainers can also store pretrained word vectors in the model. The chapter
"Neural part-of-speech taggers" of the add-ons manual
(`opennlp-addons-docs/src/docbkx/neural-postag.xml`) describes both taggers: the
features, the settings and their defaults, word vectors, the model formats,
reproducibility, and thread safety. Each code listing there is run by a test named
next to it, mostly in `FeedforwardPOSTaggerUsageTest` and `BilstmPOSTaggerUsageTest`.

## Evaluation

`ConlluPOSTaggerEvalTest` trains the taggers on a Universal Dependencies treebank and
reports the universal tag accuracy when `-Dopennlp.postag.ud.dir` names a directory
with `train.conllu` and `test.conllu`; the chapter lists its further properties.
`dev/fetch-fasttext-vectors.sh` in this module prepares fastText word vectors for it.

## Build

The module builds against the OpenNLP core version set by the `opennlp.version`
property of the root POM. Build and test it from the repository root:

```sh
mvn -pl neural-postag -am verify -Dopennlp.forkCount=1
```
