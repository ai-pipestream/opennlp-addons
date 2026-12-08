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

# Apache OpenNLP OpenVINO Embeddings Add-on

This module provides the `openvino` provider of OpenNLP's `TextEmbedderProvider`
API. It runs sentence-transformers models in ONNX or OpenVINO IR format with an
installed OpenVINO runtime, called in process through the Java Foreign Function
and Memory API. It needs Java 22 or later, `--enable-native-access=ALL-UNNAMED`
and OpenVINO 2025.1 or later; the add-ons build skips it on JDK 21. OpenVINO is
found through the `libraryDir` option of a spec, the `OPENVINO_LIB_DIR` or
`INTEL_OPENVINO_DIR` environment variables, or `java.library.path`; it is tested
on Linux on x86-64.

The unit tests run without OpenVINO against an in-JVM stand-in for its C library;
the integration tests compare the vectors with the `onnx` provider of OpenNLP
core when OpenVINO and a model are present. See the
[OpenVINO embeddings manual](../opennlp-addons-docs/src/docbkx/embeddings-openvino.xml)
for requirements, provider selection, options, thread safety, and how to run the
integration tests.
