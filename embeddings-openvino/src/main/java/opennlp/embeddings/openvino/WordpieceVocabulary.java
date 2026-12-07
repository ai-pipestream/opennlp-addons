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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

import opennlp.tools.tokenize.SubwordPiece;
import opennlp.tools.tokenize.WordpieceEncoder;
import opennlp.tools.tokenize.WordpieceTokenizer;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * A WordPiece vocabulary and the {@link WordpieceEncoder} of OpenNLP core that encodes text with
 * it. The special tokens are those of a RoBERTa vocabulary if it has the RoBERTa classification
 * and separator tokens, and those of BERT otherwise, as in the {@code onnx} provider of OpenNLP
 * core. Instances are immutable and thread-safe.
 */
final class WordpieceVocabulary {

  /** The padding token of a BERT vocabulary. */
  static final String BERT_PAD_TOKEN = "[PAD]";

  /** The padding token of a RoBERTa vocabulary. */
  static final String ROBERTA_PAD_TOKEN = "<pad>";

  private static final char JSON_OBJECT_START = '{';

  private final WordpieceEncoder encoder;
  private final Integer padTokenId;

  /**
   * Creates a vocabulary from token ids.
   *
   * @param ids The id of every token. Must not be {@code null}.
   * @param lowerCase {@code true} to lower-case and strip accents before WordPiece, as uncased
   *     models need.
   * @throws IllegalArgumentException Thrown if {@code ids} is {@code null} or lacks one of the
   *     selected classification, separator or unknown tokens.
   */
  WordpieceVocabulary(final Map<String, Integer> ids, final boolean lowerCase) {
    ParamChecks.requireNonNullArg(ids, "ids");
    final boolean roberta = ids.containsKey(WordpieceTokenizer.ROBERTA_CLS_TOKEN)
        && ids.containsKey(WordpieceTokenizer.ROBERTA_SEP_TOKEN);
    if (roberta) {
      final String unknown = ids.containsKey(WordpieceTokenizer.ROBERTA_UNK_TOKEN)
          ? WordpieceTokenizer.ROBERTA_UNK_TOKEN : WordpieceTokenizer.BERT_UNK_TOKEN;
      this.encoder = new WordpieceEncoder(ids, lowerCase, WordpieceTokenizer.ROBERTA_CLS_TOKEN,
          WordpieceTokenizer.ROBERTA_SEP_TOKEN, unknown);
      this.padTokenId = ids.get(ROBERTA_PAD_TOKEN);
    } else {
      this.encoder = new WordpieceEncoder(ids, lowerCase, WordpieceTokenizer.BERT_CLS_TOKEN,
          WordpieceTokenizer.BERT_SEP_TOKEN, WordpieceTokenizer.BERT_UNK_TOKEN);
      this.padTokenId = ids.get(BERT_PAD_TOKEN);
    }
  }

  /**
   * Reads a plain text vocabulary with one token per line, the line number being the id, as in
   * {@code vocab.txt}. An empty line is skipped but counts toward the ids of the lines after it,
   * and a byte order mark at the start is not content.
   *
   * @param file The vocabulary file. Must not be {@code null}.
   * @param lowerCase {@code true} to lower-case and strip accents before WordPiece.
   * @return The vocabulary.
   * @throws IOException Thrown if the file cannot be read.
   * @throws InvalidFormatException Thrown if the file is a JSON vocabulary, or if it lacks one of
   *     the classification, separator or unknown tokens.
   */
  static WordpieceVocabulary load(final Path file, final boolean lowerCase) throws IOException {
    ParamChecks.requireNonNullArg(file, "file");
    final String content = StringUtil.stripByteOrderMark(
        Files.readString(file, StandardCharsets.UTF_8));
    if (startsWithJsonObject(content)) {
      throw new InvalidFormatException("Vocabulary file " + file + " is JSON, but a plain text "
          + "vocabulary with one token per line, such as vocab.txt, is needed");
    }
    final Map<String, Integer> ids = new HashMap<>();
    final Iterator<String> lines = content.lines().iterator();
    for (int id = 0; lines.hasNext(); id++) {
      final String line = lines.next();
      if (!line.isEmpty()) {
        ids.put(line, id);
      }
    }
    try {
      return new WordpieceVocabulary(ids, lowerCase);
    } catch (final IllegalArgumentException e) {
      throw new InvalidFormatException("Vocabulary file " + file + ": " + e.getMessage(), e);
    }
  }

  /**
   * Encodes a text as WordPiece ids wrapped in the classification and separator tokens. A text
   * longer than {@code maxLength} is truncated, keeping the final separator token.
   *
   * @param text The text to encode. Must not be {@code null}.
   * @param maxLength The maximum number of ids, at least {@code 2}.
   * @return The ids, at least the two special tokens.
   */
  long[] encode(final CharSequence text, final int maxLength) {
    final List<SubwordPiece> pieces = encoder.encode(text);
    final int length = Math.min(pieces.size(), maxLength);
    final long[] ids = new long[length];
    for (int i = 0; i < length - 1; i++) {
      ids[i] = pieces.get(i).id();
    }
    ids[length - 1] = pieces.get(pieces.size() - 1).id();
    return ids;
  }

  /**
   * {@return whether the vocabulary has the padding token, {@value #BERT_PAD_TOKEN} or
   * {@value #ROBERTA_PAD_TOKEN} for a RoBERTa vocabulary}
   */
  boolean hasPadToken() {
    return padTokenId != null;
  }

  /**
   * {@return the id of the padding token}
   *
   * @throws IllegalStateException Thrown if the vocabulary has no padding token.
   */
  long padTokenId() {
    if (padTokenId == null) {
      throw new IllegalStateException("The vocabulary has no padding token");
    }
    return padTokenId;
  }

  /**
   * Checks whether the first character that is not white space opens a JSON object.
   *
   * @param content The file content.
   * @return {@code true} if the content starts with a JSON object.
   */
  private static boolean startsWithJsonObject(final String content) {
    for (int i = 0; i < content.length(); i++) {
      final char c = content.charAt(i);
      if (!StringUtil.isUnicodeWhitespace(c)) {
        return c == JSON_OBJECT_START;
      }
    }
    return false;
  }
}
