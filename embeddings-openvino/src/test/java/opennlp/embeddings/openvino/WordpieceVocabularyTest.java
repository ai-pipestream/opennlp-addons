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
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WordpieceVocabularyTest {

  /** Ids 0 to 6, with an empty line at id 3 that is skipped but counted. */
  private static final String VOCABULARY = "[PAD]\n[UNK]\n[CLS]\n\n[SEP]\nhello\nworld\n";

  @TempDir
  Path dir;

  private Path write(final String content) throws IOException {
    final Path file = dir.resolve("vocab.txt");
    Files.writeString(file, content, StandardCharsets.UTF_8);
    return file;
  }

  @Test
  void loadCountsEmptyLinesAndEncodesWithTheSpecialTokens() throws IOException {
    final WordpieceVocabulary vocabulary = WordpieceVocabulary.load(write(VOCABULARY), true);
    assertArrayEquals(new long[] {2, 5, 6, 4}, vocabulary.encode("Hello WORLD", 512));
    assertArrayEquals(new long[] {2, 1, 4}, vocabulary.encode("unknown", 512));
    assertArrayEquals(new long[] {2, 4}, vocabulary.encode("", 512));
    assertTrue(vocabulary.hasPadToken());
    assertEquals(0, vocabulary.padTokenId());
  }

  @Test
  void loadSkipsAByteOrderMark() throws IOException {
    final WordpieceVocabulary vocabulary =
        WordpieceVocabulary.load(write("﻿" + VOCABULARY), true);
    assertEquals(0, vocabulary.padTokenId());
  }

  @Test
  void casedEncodingKeepsCase() throws IOException {
    final WordpieceVocabulary vocabulary = WordpieceVocabulary.load(write(VOCABULARY), false);
    assertArrayEquals(new long[] {2, 1, 6, 4}, vocabulary.encode("Hello world", 512));
  }

  @Test
  void truncationKeepsTheFinalSeparator() throws IOException {
    final WordpieceVocabulary vocabulary = WordpieceVocabulary.load(write(VOCABULARY), true);
    assertArrayEquals(new long[] {2, 5, 4}, vocabulary.encode("hello world hello", 3));
    assertArrayEquals(new long[] {2, 4}, vocabulary.encode("hello world", 2));
  }

  @ParameterizedTest
  @ValueSource(strings = {"{\"[PAD]\": 0}", "  \n{\"model\": {}}", "﻿{}"})
  void aJsonVocabularyIsRejected(final String content) throws IOException {
    final Path file = write(content);
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> WordpieceVocabulary.load(file, true));
    assertEquals("Vocabulary file " + file + " is JSON, but a plain text vocabulary with one "
        + "token per line, such as vocab.txt, is needed", e.getMessage());
  }

  @Test
  void aVocabularyWithoutSpecialTokensIsRejected() throws IOException {
    final Path file = write("hello\nworld\n");
    final InvalidFormatException e = assertThrows(InvalidFormatException.class,
        () -> WordpieceVocabulary.load(file, true));
    assertTrue(e.getMessage().startsWith("Vocabulary file " + file + ": "), e.getMessage());
    assertEquals(IllegalArgumentException.class, e.getCause().getClass());
  }

  @Test
  void aRobertaVocabularyUsesItsOwnSpecialTokens() {
    final WordpieceVocabulary vocabulary = new WordpieceVocabulary(
        Map.of("<s>", 0, "<pad>", 1, "</s>", 2, "<unk>", 3, "hello", 4), true);
    assertArrayEquals(new long[] {0, 4, 3, 2}, vocabulary.encode("hello there", 512));
    assertEquals(1, vocabulary.padTokenId());
  }

  @Test
  void aVocabularyWithoutAPaddingTokenHasNone() {
    final WordpieceVocabulary vocabulary =
        new WordpieceVocabulary(Map.of("[CLS]", 0, "[SEP]", 1, "[UNK]", 2), true);
    assertFalse(vocabulary.hasPadToken());
    final IllegalStateException e =
        assertThrows(IllegalStateException.class, vocabulary::padTokenId);
    assertEquals("The vocabulary has no padding token", e.getMessage());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      // Lower casing strips accents, also a combining one, and folds case without a locale.
      "true|H\u00c9LLO W\u00f6rld|2 5 6 4",
      "true|he\u0301llo|2 5 4",
      "true|HELLO|2 5 4",
      // Cased encoding keeps them, so the accented words are unknown.
      "false|H\u00e9llo world|2 1 6 4",
      // A supplementary character is one unknown word, not two halves of a surrogate pair.
      "true|hello \ud83d\ude00 world|2 5 1 6 4",
      "true|\ud835\udc07ello|2 1 4"})
  void encodingIsUnicodeAware(final boolean lowerCase, final String text, final String ids)
      throws IOException {
    final WordpieceVocabulary vocabulary = WordpieceVocabulary.load(write(VOCABULARY), lowerCase);
    final long[] expected = new long[ids.length() / 2 + 1];
    for (int i = 0; i < expected.length; i++) {
      expected[i] = ids.charAt(2 * i) - '0';
    }
    assertArrayEquals(expected, vocabulary.encode(text, 512));
  }
}
