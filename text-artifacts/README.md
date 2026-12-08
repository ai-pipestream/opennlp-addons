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

# text-artifacts

Optional OpenNLP components, published as `org.apache.opennlp.addons:text-artifacts`.

Build and run the module tests from the repository root:

```sh
mvn -pl text-artifacts -am verify -Dopennlp.forkCount=1
```

The module builds against core `3.0.1-SNAPSHOT`. Use exact versions when consuming
snapshots; Maven version ranges may select branch snapshots ahead of releases.

## Contents

`CursorArtifactDetector` reports replacement characters, controls, noncharacters,
unpaired surrogates, private-use characters, bidi controls, zero-width and other
invisible format characters, stray variation selectors, Unicode tag characters and
mojibake as spans of the original text, in one linear scan. Two optional types, off by
default, report mojibake one UTF-8 sequence at a time (also in MacRoman) and lines that
repeat, such as running headers. Findings do not overlap; the more specific type keeps
the span. The detector is thread-safe.

`ArtifactAnnotator` writes the findings of any `ArtifactDetector` to the
`opennlp:artifacts` document layer. The manual chapter "Text Artifact Detection"
describes each type and its context rules; every listing in it runs as a test in
`ArtifactsManualExampleTest`.

The Windows-1252 mapping of bytes 0x80 to 0x9F comes from the Unicode mapping table
`CP1252.TXT`, under the Unicode License V3 included in `LICENSE`. The MacRoman mapping
comes from the macintosh index of the WHATWG Encoding Standard, under the Creative
Commons Attribution 4.0 International License.
