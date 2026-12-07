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
and Memory API. It needs Java 22 or later and `--enable-native-access=ALL-UNNAMED`,
and the add-ons build skips it on JDK 21. See the
[OpenVINO embeddings manual](../opennlp-addons-docs/src/docbkx/embeddings-openvino.xml)
for requirements, provider selection, options, and thread safety.
