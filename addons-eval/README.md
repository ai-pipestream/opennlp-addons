<!--
   Licensed to the Apache Software Foundation (ASF) under one or more
   contributor license agreements.  See the NOTICE file distributed with
   this work for additional information regarding copyright ownership.
   The ASF licenses this file to You under the Apache License, Version 2.0
   (the "License"); you may not use this file except in compliance with
   the License.  You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
-->

# addons-eval

The evaluation suite of the OpenNLP add-ons. It mirrors core's `opennlp-eval-tests`
module: each eval test runs the production code of one add-on on downloaded data,
skips with a message that names the missing data and how to get it, and holds the
measured figures against regression floors when the data is present. Every run writes
one TSV report per evaluation under `target/eval-reports/` and prints one summary line
per metric.

The module depends on the add-ons it evaluates (`subword`, `embeddings-core`,
`neural-postag`, `coref`, `coref-formats`), so it builds after them.

The chapter "Add-on evaluation suite" of the add-ons manual
(`opennlp-addons-docs/src/docbkx/addons-eval.xml`) explains each evaluation, its data and
its metrics in full. Each code listing there is run by `EvalSuiteExampleTest`.

## What is in the module

- `EvalData` (main): locates the eval root and the downloaded models.
- `EvalReport` (main): one metric with its threshold and verdict, written as TSV.
- `EvalRuns` (test): the skip rules, the report step and the fixture eval root shared by
  the eval tests.
- Five eval tests, one per evaluation. Each has one test that needs downloaded data and
  fixture tests that run the same code on small files in the test resources, so a plain
  build checks the parsing and the metrics of every evaluation.

## How to run

A plain build runs the unit and fixture tests and skips the five data-gated tests:

```
mvn -pl addons-eval -am verify
```

With data in place, point the suite at the eval root (or set `OPENNLP_ADDONS_EVAL_DIR`):

```
mvn -pl addons-eval -am verify -Dopennlp.addons.eval.dir=/data/eval
```

One evaluation at a time:

```
mvn -pl addons-eval -am test -Dtest=GapEvalTest -Dsurefire.failIfNoSpecifiedTests=false \
  -Dopennlp.addons.eval.dir=/data/eval
```

`-am` builds the evaluated add-ons from the same checkout; without it Maven takes them
from the local repository, which may hold older builds. Reports land in
`addons-eval/target/eval-reports/<evaluation>.tsv` with the columns `metric`, `dataset`,
`model`, `value`, `threshold` and `pass`; `vector-search.tsv`, `sentencepiece.tsv`,
`ud.tsv`, `ontogum.tsv` and `gap.tsv`. A metric with threshold `0.0000` is recorded for
comparison and not gated. A missed threshold fails the test and lists every missed metric.

## Where the data lives

`EvalData` resolves two directories:

| Directory | Resolution order |
|---|---|
| models | `.opennlp` below the `OPENNLP_DOWNLOAD_HOME` system property, else the `OPENNLP_DOWNLOAD_HOME` environment variable, else the user's home. Core's `DownloadUtil` stores models in the same place but reads only the system property. |
| eval root | `-Dopennlp.addons.eval.dir`, else the `OPENNLP_ADDONS_EVAL_DIR` environment variable, else `<models>/eval`. |

A blank setting counts as unset. With nothing set the layout is:

```
~/.opennlp/
  en-ner-person.bin  en-ner-location.bin  en-ner-organization.bin
  en-chunker.bin  en-pos-maxent.bin
  opennlp-en-ud-ewt-sentence-1.3-2.5.4.bin  opennlp-en-ud-ewt-tokens-1.3-2.5.4.bin
  eval/
    vector-search/
      model/              a StaticEmbeddingModel directory (vocab.txt, model.safetensors, ...)
      passages.jsonl      normalized passages
      dictionary.tsv      dictionary entries, headword and definition
    sentencepiece/
      <name>.model        a pre-trained SentencePiece model
      <name>.fixtures.tsv its reference encodings
    ud/
      train.conllu        a UD treebank's train split, renamed or linked
      test.conllu         its test split
    coref/
      ontogum/*.conllu    OntoGUM or CorefUD documents with Entity= annotations
      gap/gap-development.tsv
```

## Getting the data

| Data | How to get it |
|---|---|
| `vector-search/` | `dev/legal-corpus/README.md`: the fetch scripts download the Bouvier dictionary and the case law volumes, and the `embeddings` commands `NormalizeDictionary`, `NormalizeReporter` and `DistillModel` write `dictionary.tsv`, `passages.jsonl` and the model directory. Link those three into `vector-search/`. |
| `sentencepiece/` | Copy pre-trained SentencePiece `.model` files, then run `subword/src/test/resources/opennlp/subword/sentencepiece/gen_real_fixtures.py <dir>` with the Python `sentencepiece` package to write a `.fixtures.tsv` next to each. A model without fixtures is left out with a message. |
| `ud/` | The train and test splits of a Universal Dependencies treebank, such as `en_ewt-ud-train.conllu` and `en_ewt-ud-test.conllu` of https://github.com/UniversalDependencies/UD_English-EWT, linked as `train.conllu` and `test.conllu`. |
| `coref/ontogum/` | The `.conllu` files of one split from `coref/ontogum/conllu` of a GUM checkout, https://github.com/amir-zeldes/gum; its `splits.md` lists the documents of each split. |
| `coref/gap/` | `gap-development.tsv` of https://github.com/google-research-datasets/gap-coreference. |
| `en-*.bin` | The OpenNLP 1.5 models, https://downloads.sourceforge.net/project/opennlp/models-1.5/. |
| `opennlp-en-ud-ewt-*.bin` | The Universal Dependencies models of the 1.3 release, https://dlcdn.apache.org/opennlp/models/ud-models-1.3/. |

The skip message of each test names the first missing path and the same source.

The data is downloaded by the person running the suite and never enters the repository.
Check each corpus's license before any use beyond measurement: GUM annotations are CC BY
4.0 and its texts carry their own licenses; GAP is Apache License 2.0; UD treebanks are
licensed per treebank; the legal corpus sources are listed in
`dev/legal-corpus/LICENSING.md`.

## The evaluations

| Test | Calls | Data | Models | Gated metrics |
|---|---|---|---|---|
| `VectorSearchEvalTest` | `SearchEvaluator.run` (embeddings-core), 4 bits, seed 42, top 10 | `vector-search/` | none | `fidelity.recallAt10` >= 0.80, `fidelity.rank1Agreement` >= 0.50, `halfPassage.recallAt10` >= 0.50 exact and >= 0.40 quantized, `definitionToHeadword.mrr` >= 0.02 |
| `SentencePieceParityEvalTest` | `SentencePieceTokenizer.encode` and `normalize` (subword) | `sentencepiece/` | none | `fixtures` >= 30, `piece.parity` and `normalized.parity` = 1.0 per model |
| `BilstmPosEvalTest` | `BilstmPOSTrainer.train` with `Settings.defaults()`, `BilstmPOSTagger` (neural-postag), core's `POSEvaluator` over `ConlluPOSSampleStream` | `ud/` | none | `upos.accuracy` >= 0.85 |
| `OntoGumEvalTest` | `ConlluCorefDocumentStream` (coref-formats), `CorefAnnotator` and `CorefScorer` (coref), core's `NameFinderAnnotator` and `ChunkerAnnotator` | `coref/ontogum/` | three `en-ner-*.bin`, `en-chunker.bin` | `conll` >= 0.30 |
| `GapEvalTest` | `CorefAnnotator` (coref) over core's sentence, token, POS, name finder and chunker annotators | `coref/gap/gap-development.tsv` | the two `opennlp-en-ud-ewt` models, `en-pos-maxent.bin`, three `en-ner-*.bin`, `en-chunker.bin` | `f1` >= 0.20 |

The thresholds are regression floors below the measured figures; they catch a broken
pipeline, not a small loss, so compare the TSV reports across commits to see smaller
changes. Measured with the models above:

| Evaluation | Data | Figures |
|---|---|---|
| `OntoGumEvalTest` | the 32 documents of the OntoGUM test split | `conll` 0.4677, `muc.f1` 0.5445, `bcubed.f1` 0.4544, `ceafe.f1` 0.4042, `mentions.f1` 0.6810 |
| `GapEvalTest` | the 2000 snippets of `gap-development.tsv` | `f1` 0.2431, `f1.masculine` 0.2537, `f1.feminine` 0.2327, `bias.feminine.over.masculine` 0.9172 |
| `BilstmPosEvalTest` | UD English EWT train and test, four threads | `upos.accuracy` 0.9450 over 24742 words, `train.seconds` 1394 |

The coreference figures are the rule-based figures of `coref/README.md`; the trained
ranker scores higher on both. The vector search floors have no measured baseline yet. The BiLSTM model name
records the thread count, because training is reproducible per seed and thread count and
`Settings.defaults()` uses one thread per processor.

## The readers

The SentencePiece and GAP readers of this module reject malformed input with an
`InvalidFormatException` that names the file and line instead of skipping it:

- `.fixtures.tsv`: one line per input, `input`, piece count `c`, then `c` groups of
  piece, id, start and end, then the normalized form, `3 + 4c` columns in all. Cells use
  the escapes of the generator: `\t`, `\n` and `\r` for the controls, `\s` for a space,
  `\d` for U+2014, `\\` for a backslash and `\e` for the empty value. A byte order mark on
  the first line is dropped.
- GAP TSV: the columns `ID`, `Text`, `Pronoun`, `Pronoun-offset`, `A`, `A-offset`,
  `A-coref`, `B`, `B-offset`, `B-coref` and `URL`, of which the first ten are required; a
  first line starting with `ID` and a tab is the header, and empty lines are skipped. The
  pronoun must be one of he, him, his, she, her, hers and the labels `TRUE` or `FALSE`,
  both in any case, and each offset must mark its name in the text. Offsets count Unicode
  code points, as in the GAP release.

The OntoGUM partition keeps a span that the gold or predicted chains file under two
chains with the chain of the lower identifier, as the harness of `coref-formats` does, and
drops singletons.

## CI cache

The `maven.yml` workflow caches `~/.opennlp`, keyed on the operating system and the hash
of `.github/models-manifest.txt`, the list of files the evaluations read, and exports
`OPENNLP_DOWNLOAD_HOME` as an environment variable, which `EvalData` reads. No workflow
step downloads the models or the eval data, so the data-gated tests skip in CI and the
fixture tests carry the coverage there.

## Follow-ups

Some evaluation logic lives only in the test trees of the add-ons and is not on this
module's compile path. This module uses production code where it exists and keeps the
remaining glue small; moving the following into main code would let it be shared:

- `embeddings-cli` test tree: `HnswFloatIndex` and `HnswBaseline`, the Lucene HNSW
  baseline run alongside `SearchEvaluator`. It is not run here because Lucene and the
  classes are test scoped; a small `embeddings-lucene` module would make the baseline a
  production evaluator.
- `subword` test tree: `SentencePieceFixtures`, the reader of the `.fixtures.tsv` parity
  format. `SentencePieceParityEvalTest` has its own, stricter reader.
- `neural-postag` test tree: the word-based CoNLL-U sample stream in
  `ConlluPOSTaggerEvalTest`, which keeps syntactic words where core's `ConlluStream`
  merges multiword tokens. `BilstmPosEvalTest` uses core's stream, so its figure differs
  slightly on treebanks with contractions.
- `coref-formats` test tree: `CorefEvalSupport` (the three-model entity layer) and the GAP
  row reader of `GapCorefEvalTest`. Here the entity layer is core's `NameFinderAnnotator`
  over a composite of the three finders, and `GapEvalTest` has its own, stricter reader.
