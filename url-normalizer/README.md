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


# url-normalizer

Optional OpenNLP components, published as `org.apache.opennlp.addons:url-normalizer`.

`BoundedUrlCharSequenceNormalizer` replaces each `http` or `https` URL, with its port,
userinfo, path, query and fragment as it is bounded in running text, and each email
address with one space. Since 3.0.0 core's `UrlCharSequenceNormalizer` produces the same
output by default, which `CoreParityTest` checks, and keeps the ASCII-bounded output of the
language detector models before 3.0.0 under `CompatibilityMode.LEGACY`; this normalizer has
no compatibility mode.

Beyond core's output it offers:

- `find(CharSequence)`, which reports each replaced URL and address as a `Span` typed `url`
  or `email`, with UTF-16 offsets of the input.
- `normalizeAligned(CharSequence)`, which maps each replacement space back to what it
  replaced, so the normalizer runs in an aligned `TextNormalizer` pipeline.
- `withInternationalizedAddresses()`, which also replaces addresses with non-ASCII letters,
  digits, and marks, such as `José@example.com` or `用户@例子.广告`, and takes the full stop
  characters U+3002, U+FF0E and U+FF61 as dots in the domain.

The manual chapter `opennlp-addons-docs/src/docbkx/url-normalizer.xml` describes the URL
and address boundaries, and `UrlNormalizerManualExampleTest` runs its examples.

The add-on builds against OpenNLP core `3.0.1-SNAPSHOT`.

Build and run the module tests from the repository root:

```sh
mvn -pl url-normalizer -am verify -Dopennlp.forkCount=1
```

## Source

Migrated from [ai-pipestream/opennlp OPENNLP-1946-url-normalizer-strict](https://github.com/ai-pipestream/opennlp/tree/5a5fd37343c538e9f2f0982c96b443f91750300c).
The classes moved from core's `opennlp.tools.util.normalizer` to `opennlp.tools.normalizer.url`.
The add-on keeps a copy of the email scan, because core's `MailAddressScan` is internal.
