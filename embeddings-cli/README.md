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

# Embeddings command line tools

The archive contains the embedding libraries, their runtime dependencies and
launchers. Java 21 or later is required. Extract the zip or tar.gz archive and run:

```sh
bin/opennlp-embeddings
bin/opennlp-embeddings DistillModel help
bin/opennlp-embeddings AssembleModel help
```

Without arguments the launcher lists the tools; a tool prints its help when it
gets no arguments or `help`. Windows launchers use the same names with `.bat`.
The shorter `embeddings` launcher is also included. The launchers load the
libraries next to them and do not read `OPENNLP_HOME`, which names the core
OpenNLP distribution.

- `JAVA_HOME` chooses the Java installation.
- `JAVA_HEAP` sets the maximum heap, for example `JAVA_HEAP=8g`; without it the
  JVM default applies. A distillation keeps the teacher's whole table in the
  heap: bge-m3, 250,002 rows of 1024 floats, takes about 1 GB before the
  principal components are computed.
- `conf/log4j2.xml` configures the console logging.

## Tools

`DistillModel` distills a sentence-transformer teacher, a local directory or a
Hugging Face model id, into a static embedding model, then assembles and loads
the output to verify it:

```sh
JAVA_HEAP=8g bin/opennlp-embeddings DistillModel -teacher BAAI/bge-m3 -out bge-m3-static
bin/opennlp-embeddings DistillModel -teacher teacher -out static-model -pcaDims 2 -terms terms.tsv
```

`-pcaDims` defaults to 256. `-terms` names a UTF-8 file with one term per line;
text after a tab is ignored, so a learned vocabulary TSV works unchanged.

`AssembleModel` completes a downloaded distillation in place, deriving the
missing WordPiece files, and loads it to verify it:

```sh
bin/opennlp-embeddings AssembleModel -modelDir model2vec-model
```

The training guide, `embeddings/TRAINING.md`, walks through a distillation, and
the manual chapter on static embeddings describes every option and the printed
output.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The tool ran, or printed its help or the list of tools. |
| 1 | An unknown tool, an argument error (followed by the help), a teacher, model or output directory that cannot be used, a malformed file, or a teacher no provider supports. |
| -1, 255 in a POSIX shell | A term file that does not exist, a file that cannot be read, written or downloaded, or a teacher that fails while it encodes. |

## Build from source

From the addons repository root, with the selected core snapshot available:

```sh
mvn -pl embeddings-cli -am verify -Dopennlp.forkCount=1
```

The archives are written to `embeddings-cli/target/`. The build extracts the
archive into a path with spaces and runs the Linux and macOS shell launchers:
the tool listing, help, exit codes, `JAVA_HEAP`, a distillation of a small ONNX
teacher and the assembly of a SentencePiece model, with only the libraries the
archive ships. The same test runs the Windows launchers when the build runs on
Windows.

The library README and training guide are in `embeddings/`. Developer tools are
in `dev/embeddings/`; the ONNX fixture generator is included at its source path.
Dependency license and notice files are retained in their jars and extracted into
`licenses/`. These research snapshot archives are development builds.
