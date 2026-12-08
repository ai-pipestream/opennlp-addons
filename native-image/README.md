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


# native-image

Optional OpenNLP components, published as `org.apache.opennlp.addons:native-image`.

Add this jar next to the OpenNLP modules an application uses, and the GraalVM image builder
picks up its reachability metadata for `opennlp-api`, `opennlp-runtime`, `opennlp-ml-commons`,
`opennlp-ml-maxent`, `opennlp-ml-perceptron` and `opennlp-ml-bayes`:

- the constructors core creates by class name (tool factories, serializers, feature generator
  factories, sequence codecs, document categorizer feature generators, trainers, data indexers,
  string interners, model readers and writers, model classes), and the `INSTANCE` field of the
  singleton tokenizers a model can name;
- the routines the Finnish and Indonesian Snowball stemmers find through method handles;
- the resources core reads by a computed name (stopword lists, UAX 29 and normalizer tables,
  default feature descriptors, the version file).

Like the other add-ons, the module builds against the core version set by `opennlp.version` in
the root pom. `ReachabilityMetadataGenerator` (in the tests) writes the metadata from the core
jars; it is never edited by hand. The manual chapter "GraalVM native image" lists what is
registered and what an application has to register itself.

`NativeSmoke` is a minimal native OpenNLP application and the smoke test for the image. It
takes the model directory as its only argument, exits with status 1 when a check fails and
with status 2 when the directory or a model file is missing.

Build and run the module tests from the repository root:

```sh
mvn -pl native-image -am verify -Dopennlp.forkCount=1
```

Build and run the image (GraalVM JDK 25 or later, models as named in `NativeSmoke`):

```sh
mvn -Pnative -pl native-image -am verify -Dopennlp.native.models=/path/to/models
```

After a core upgrade, `ReachabilityMetadataTest` fails until the metadata is regenerated:

```sh
mvn -pl native-image test-compile
java -cp "$(mvn -q -pl native-image dependency:build-classpath -Dmdep.outputFile=/dev/stdout):native-image/target/test-classes" \
    opennlp.tools.nativeimage.ReachabilityMetadataGenerator native-image/src/main/resources
```
