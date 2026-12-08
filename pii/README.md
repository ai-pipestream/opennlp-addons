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

# pii

Detection, masking and pseudonymization of personally identifiable information for
OpenNLP, published as `org.apache.opennlp.addons:pii`. Detectors are hand-written
scanners without regular expressions or models, and report exact UTF-16 spans over the
original text.

The module offers:

- `CursorPiiExtractor` for email addresses, phone numbers, IBANs and payment cards,
  validated by IANA top-level domains, calling-code lengths, the ISO 13616 registry and
  the Luhn check.
- Opt-in detectors, grouped by `PiiPacks`: network addresses, credentials (AWS keys,
  GitHub tokens, JWTs, URL credentials), Bitcoin and Ethereum addresses, ABA routing
  numbers, United States, United Kingdom, German and Canadian identifiers, and IMEIs.
- `CompositePiiExtractor` to combine detectors, `AllowListPiiExtractor` and
  `PiiAllowList` to drop known values, `DenyListPiiExtractor` and `PiiTermList` to
  report caller-supplied terms, and `PiiLabelWindow` for label-gated identifiers.
- `PiiAnnotator`, which writes the `opennlp:pii` layer of a `Document`.
- `Masker` with `MaskPolicy` and `MaskPolicies` for length-preserving redaction,
  `Pseudonymizer` and `HmacTokenizer` for labels and keyed tokens with offset mapping
  through `PiiRewrite`, and `PiiAuditReport` for counts without values.

The manual chapter `opennlp-addons-docs/src/docbkx/pii.xml` describes each feature;
every Java listing in it runs as a method of `PiiManualExampleTest`.

Build and run the module tests from the repository root:

```sh
mvn -pl pii -am verify -Dopennlp.forkCount=1
```

The module builds against core `3.0.1-SNAPSHOT`. Use exact versions when consuming
snapshots; Maven version ranges may select branch snapshots ahead of releases.

## Reference data

The Bash commands in `dev/` use JDK 21 source launch mode. They need no Python
interpreter or additional Java libraries. The offline input environment variables
and `--check` are described in the manual chapter. The generator sources and their
tests live under `pii/src/test/java`.

Run the generator validation and command tests with:

```sh
mvn -pl pii -am test -Dopennlp.forkCount=1 \
  '-Dtest=ReferenceDataGenerator*Test' -Dsurefire.failIfNoSpecifiedTests=false
```
