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
package opennlp.embeddings;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import opennlp.subword.sentencepiece.SentencePieceTokenizer;

/**
 * Teacher directories for distillation tests: the tokenizer files a teacher ships, written
 * without a graph, so that a test pairs them with a {@link LookupTeacherEncoder} installed
 * through {@link FakeTeacherEncoderProvider}.
 */
final class DistillationFixtures {

  /** The special tokens that lead the vocabulary of a WordPiece fixture teacher, in id order. */
  static final List<String> WORDPIECE_SPECIALS = List.of("[PAD]", "[UNK]", "[CLS]", "[SEP]");

  /** The teacher id of {@code [CLS]}, which opens every sequence of a WordPiece fixture. */
  static final long CLS_ID = 2;

  /** The teacher id of {@code [SEP]}, which closes every sequence of a WordPiece fixture. */
  static final long SEP_ID = 3;

  /** The teacher id of {@code <s>} in the Unigram fixture, the trained model's own id. */
  static final long BOS_ID = 1;

  /** The teacher id of {@code </s>} in the Unigram fixture, the trained model's own id. */
  static final long EOS_ID = 2;

  /** The trained SentencePiece file name the Unigram fixture teacher ships. */
  static final String SENTENCEPIECE_FILE = "spiece.model";

  /** Not instantiable. */
  private DistillationFixtures() {
  }

  /**
   * Writes the tokenizer files of a lower-casing BERT-style teacher: {@code [PAD]}, {@code [UNK]},
   * {@code [CLS]} and {@code [SEP]} at ids 0 to 3 as special added tokens, then the content
   * tokens from id 4, a {@code BertProcessing} post-processor wrapping each sequence in
   * {@code [CLS]} and {@code [SEP]}, and a {@code tokenizer_config.json} naming the pad token.
   *
   * @param directory     The teacher directory; created when missing.
   * @param contentTokens The vocabulary after the special tokens, in id order.
   * @return The teacher directory.
   * @throws IOException Thrown if a file cannot be written.
   */
  static Path writeWordpieceTeacher(Path directory, List<String> contentTokens)
      throws IOException {
    Files.createDirectories(directory);
    final StringBuilder json = new StringBuilder("{\"version\":\"1.0\",")
        .append("\"normalizer\":{\"type\":\"BertNormalizer\",\"lowercase\":true},")
        .append("\"added_tokens\":[");
    for (int id = 0; id < WORDPIECE_SPECIALS.size(); id++) {
      json.append(id == 0 ? "" : ",").append("{\"id\":").append(id).append(",\"content\":")
          .append(JsonStrings.quote(WORDPIECE_SPECIALS.get(id))).append(",\"special\":true}");
    }
    json.append("],\"post_processor\":{\"type\":\"BertProcessing\",")
        .append("\"cls\":[\"[CLS]\",").append(CLS_ID).append("],")
        .append("\"sep\":[\"[SEP]\",").append(SEP_ID).append("]},")
        .append("\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"vocab\":{");
    final List<String> vocabulary = new ArrayList<>(WORDPIECE_SPECIALS);
    vocabulary.addAll(contentTokens);
    for (int id = 0; id < vocabulary.size(); id++) {
      json.append(id == 0 ? "" : ",").append(JsonStrings.quote(vocabulary.get(id)))
          .append(':').append(id);
    }
    Files.writeString(directory.resolve(ModelFileNames.TOKENIZER_JSON),
        json.append("}}}").toString());
    Files.writeString(directory.resolve(ModelFileNames.TOKENIZER_CONFIG),
        "{\"pad_token\":\"[PAD]\"}");
    return directory;
  }

  /**
   * Writes the tokenizer files of a Unigram teacher around the trained tiny SentencePiece model:
   * the model itself as {@value #SENTENCEPIECE_FILE}, and a {@code tokenizer.json} whose
   * vocabulary is every piece of that model in its own id order, with a template post-processor
   * that wraps each sequence in {@code <s>} and {@code </s>}.
   *
   * @param directory The teacher directory; created when missing.
   * @return The vocabulary of the teacher, in id order.
   * @throws IOException Thrown if the fixture cannot be read or a file cannot be written.
   */
  static List<String> writeUnigramTeacher(Path directory) throws IOException {
    Files.createDirectories(directory);
    final Path model = directory.resolve(SENTENCEPIECE_FILE);
    try (InputStream in = DistillationFixtures.class
        .getResourceAsStream(EmbeddingTestFixtures.TINY_UNIGRAM_RESOURCE)) {
      Files.write(model, in.readAllBytes());
    }
    final SentencePieceTokenizer tokenizer = SentencePieceTokenizer.load(model);
    final List<String> vocabulary = new ArrayList<>(tokenizer.vocabularySize());
    final StringBuilder json = new StringBuilder("{\"version\":\"1.0\",")
        .append("\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":[")
        .append("{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}},")
        .append("{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},")
        .append("{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}}],")
        .append("\"special_tokens\":{\"<s>\":{\"id\":\"<s>\",\"ids\":[").append(BOS_ID)
        .append("]},\"</s>\":{\"id\":\"</s>\",\"ids\":[").append(EOS_ID).append("]}}},")
        .append("\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[");
    for (int id = 0; id < tokenizer.vocabularySize(); id++) {
      vocabulary.add(tokenizer.idToPiece(id));
      json.append(id == 0 ? "" : ",").append('[').append(JsonStrings.quote(tokenizer.idToPiece(id)))
          .append(",-1.0]");
    }
    Files.writeString(directory.resolve(ModelFileNames.TOKENIZER_JSON),
        json.append("]}}").toString());
    return vocabulary;
  }

  /**
   * {@return a table of seeded Gaussian values, one row per teacher id}
   *
   * @param rows      The number of teacher ids.
   * @param dimension The hidden dimension.
   * @param seed      The seed, so the table is the same in every run.
   */
  static float[][] gaussianTable(int rows, int dimension, long seed) {
    final Random random = new Random(seed);
    final float[][] table = new float[rows][dimension];
    for (final float[] row : table) {
      for (int d = 0; d < dimension; d++) {
        row[d] = (float) random.nextGaussian();
      }
    }
    return table;
  }

  /**
   * {@return the rows of the distilled matrix in a model directory}
   *
   * @param modelDirectory The distilled model directory.
   * @throws IOException Thrown if the matrix cannot be read.
   */
  static float[][] distilledRows(Path modelDirectory) throws IOException {
    final SafetensorsFile file =
        SafetensorsFile.read(modelDirectory.resolve(ModelFileNames.SAFETENSORS));
    final String name = file.singleMatrixTensorName();
    final int[] shape = file.tensorInfo(name).shape();
    final float[] values = file.readFloats(name);
    final float[][] rows = new float[shape[0]][shape[1]];
    for (int row = 0; row < shape[0]; row++) {
      System.arraycopy(values, row * shape[1], rows[row], 0, shape[1]);
    }
    return rows;
  }
}
