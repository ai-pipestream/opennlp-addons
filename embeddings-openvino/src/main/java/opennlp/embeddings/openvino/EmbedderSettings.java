/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package opennlp.embeddings.openvino;

import java.nio.file.Path;

/**
 * The options of an {@link OpenVinoTextEmbedder}, read from a provider spec by
 * {@link OpenVinoTextEmbedderProvider}.
 *
 * @param vocabulary The vocabulary file, resolved against the directory of the model.
 * @param lowerCase {@code true} to lower-case and strip accents before WordPiece.
 * @param pooling How token vectors are pooled.
 * @param normalize {@code true} to scale every vector to unit length.
 * @param maxLength The maximum number of tokens per input, at least {@code 2}.
 * @param padding How batches are padded, possibly {@link PaddingStrategy#AUTO}.
 * @param device The OpenVINO device name.
 * @param inferencePrecision The inference precision hint of OpenVINO, or {@code null} for the
 *     default of the device.
 * @param libraryDir The directory of the OpenVINO C library, or {@code null} to search the
 *     default locations.
 */
record EmbedderSettings(Path vocabulary, boolean lowerCase, Pooling pooling, boolean normalize,
    int maxLength, PaddingStrategy padding, String device, String inferencePrecision,
    Path libraryDir) {
}
