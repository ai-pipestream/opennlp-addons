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

/**
 * How {@link OpenVinoTextEmbedder#embedAll(java.util.List)} forms the batches of one call. The
 * names and their meaning are those of the {@code padding} option of the {@code onnx} provider of
 * OpenNLP core. A padded position has the padding token id and an attention mask of {@code 0}, and
 * pooling reads only the positions whose mask is set, so the strategies give the same vectors up
 * to floating-point rounding, provided the model has an {@code attention_mask} input and honors
 * it.
 */
enum PaddingStrategy {

  /**
   * {@link #LONGEST} if the model has an {@code attention_mask} input and a token output, and the
   * vocabulary has a padding token; {@link #EXACT_LENGTH} otherwise.
   */
  AUTO,

  /** No padding: a batch holds inputs of one tokenized length. */
  EXACT_LENGTH,

  /** Inputs are ordered by length and each batch is padded to its longest input. */
  LONGEST,

  /**
   * Every input is padded to the maximum length, in single calls such as
   * {@link OpenVinoTextEmbedder#embed(CharSequence)} as well.
   */
  MAX_LENGTH
}
