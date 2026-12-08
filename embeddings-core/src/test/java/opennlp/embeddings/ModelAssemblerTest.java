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
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.subword.sentencepiece.SentencePieceTokenizer;
import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The assembler completes a distilled directory into a loadable one: it derives the WordPiece
 * {@code vocab.txt} and {@code tokenizer_config.json} from {@code tokenizer.json}, leaves existing
 * files alone, and assembles a Model2Vec Unigram tokenizer directly from {@code tokenizer.json}.
 */
class ModelAssemblerTest {

  // A WordPiece tokenizer.json with a five-entry vocab dictionary (no [CLS]/[SEP], as Model2Vec
  // ships) and a BERT normalizer that lower-cases. The dictionary is written out of id order to
  // prove the assembler sorts it.
  private static final String WORDPIECE_TOKENIZER_JSON =
      "{\"version\":\"1.0\","
          + "\"normalizer\":{\"type\":\"BertNormalizer\",\"strip_accents\":null,"
          + "\"lowercase\":true},\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\","
          + "\"vocab\":{\"[PAD]\":0,\"hello\":2,\"[UNK]\":1,\"cat\":4,\"world\":3}}}";

  private static final float[][] ROWS = {
      {0f, 0f, 0f},       // [PAD]
      {1f, 10f, 100f},    // [UNK]
      {2f, 20f, 200f},    // hello
      {3f, 30f, 300f},    // world
      {4f, 40f, 400f},    // cat
  };

  static Path writeWordpieceDistillation(Path dir) throws IOException {
    Files.writeString(dir.resolve("tokenizer.json"), WORDPIECE_TOKENIZER_JSON);
    Files.writeString(dir.resolve("config.json"),
        "{\"model_type\":\"model2vec\",\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", ROWS));
    return dir;
  }

  @Test
  void testDerivesTheWordpieceVocabularyAndConfigInIdOrder(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);

    final ModelAssembler.Result result = ModelAssembler.assemble(dir);

    assertEquals("WordPiece", result.family());
    assertEquals(3, result.dimension());
    assertEquals(5, result.vocabularySize());
    assertTrue(result.wroteVocabulary());
    assertTrue(result.wroteTokenizerConfig());
    // The vocab.txt must be the dictionary in id order, not the order it was written.
    assertEquals(List.of("[PAD]", "[UNK]", "hello", "world", "cat"),
        Files.readAllLines(dir.resolve("vocab.txt")));
    // The casing comes from the BERT normalizer's lowercase flag.
    assertTrue(Files.readString(dir.resolve("tokenizer_config.json")).contains("\"do_lower_case\": true"));
  }

  @Test
  void testAssembledDirectoryEmbeds(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    ModelAssembler.assemble(dir);

    final StaticEmbeddingModel model = StaticEmbeddingModel.load(dir);
    // (hello[row 2] + world[row 3]) / 2 = (2 + 3) / 2 in the first component; the model has no
    // frame tokens, so only the two content pieces pool.
    assertEquals(2.5f, model.embed("hello world")[0], 1e-5f);
  }

  @Test
  void testLeavesExistingFilesUntouched(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    // A vocab.txt the caller already wrote must not be overwritten.
    Files.write(dir.resolve("vocab.txt"), List.of("[PAD]", "[UNK]", "hello", "world", "cat"));
    Files.writeString(dir.resolve("tokenizer_config.json"), "{\"do_lower_case\": false}");

    final ModelAssembler.Result result = ModelAssembler.assemble(dir);

    assertFalse(result.wroteVocabulary());
    assertFalse(result.wroteTokenizerConfig());
    assertTrue(Files.readString(dir.resolve("tokenizer_config.json")).contains("false"));
  }

  @Test
  void testRejectsAMissingDistillationFile(@TempDir Path dir) throws IOException {
    Files.writeString(dir.resolve("tokenizer.json"), WORDPIECE_TOKENIZER_JSON);
    // no model.safetensors, no config.json
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> ModelAssembler.assemble(dir));
    assertEquals("Model directory " + dir + " has no model.safetensors; it does not look like a "
        + "distilled model directory", e.getMessage());
  }

  @Test
  void testRejectsANullDirectory() {
    final IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> ModelAssembler.assemble(null));
    assertEquals("modelDirectory must not be null", e.getMessage());
  }

  @Test
  void testRejectsAPathThatIsNotADirectory(@TempDir Path dir) throws IOException {
    final Path file = Files.writeString(dir.resolve("model.safetensors"), "");
    final Path missing = dir.resolve("missing");

    for (final Path path : List.of(file, missing)) {
      final IllegalArgumentException e =
          assertThrows(IllegalArgumentException.class, () -> ModelAssembler.assemble(path));
      assertEquals("Model directory does not exist or is not a directory: " + path,
          e.getMessage());
    }
  }

  @Test
  void testRejectsATokenizerFamilyItCannotLoad(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    final Path tokenizerJson = dir.resolve("tokenizer.json");
    Files.writeString(tokenizerJson,
        "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> ModelAssembler.assemble(dir));
    assertEquals(tokenizerJson + " has a 'BPE' tokenizer model; only WordPiece and Unigram "
        + "(SentencePiece) distillations are supported", e.getMessage());
    assertFalse(Files.exists(dir.resolve("vocab.txt")));
  }

  @Test
  void testRejectsATokenizerWithoutAModelType(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    final Path tokenizerJson = dir.resolve("tokenizer.json");
    Files.writeString(tokenizerJson, "{\"model\":{\"vocab\":{\"a\":0}}}");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> ModelAssembler.assemble(dir));
    assertEquals(tokenizerJson + " has no model.type", e.getMessage());
  }

  @Test
  void testRejectsAWordpieceVocabularyThatIsNotADictionary(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    Files.writeString(dir.resolve("tokenizer.json"),
        "{\"model\":{\"type\":\"WordPiece\",\"vocab\":[\"[PAD]\",\"[UNK]\"]}}");

    final InvalidFormatException e =
        assertThrows(InvalidFormatException.class, () -> ModelAssembler.assemble(dir));
    assertEquals("tokenizer.json in " + dir + " has no model.vocab dictionary; cannot derive "
        + "vocab.txt", e.getMessage());
    assertFalse(Files.exists(dir.resolve("tokenizer_config.json")));
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "{\"type\":\"BertNormalizer\",\"lowercase\":true}|true",
      "{\"type\":\"BertNormalizer\",\"lowercase\":false}|false",
      // The tokenizers library lower-cases when a BERT normalizer omits the flag.
      "{\"type\":\"BertNormalizer\"}|true",
  })
  void testWritesTheCasingOfTheBertNormalizer(String normalizer,
      boolean lowerCase, @TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    Files.writeString(dir.resolve("tokenizer.json"), WORDPIECE_TOKENIZER_JSON.replace(
        "{\"type\":\"BertNormalizer\",\"strip_accents\":null,\"lowercase\":true}", normalizer));

    ModelAssembler.assemble(dir);

    assertEquals("{\n  \"do_lower_case\": " + lowerCase + "\n}\n",
        Files.readString(dir.resolve("tokenizer_config.json")));
  }

  @Test
  void testReportsADirectoryThatDoesNotLoadAfterAssembly(@TempDir Path dir) throws IOException {
    writeWordpieceDistillation(dir);
    // Four rows for a five-token vocabulary: the files are well formed, but they do not fit.
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{0f}, {1f}, {2f}, {3f}}));

    final Exception e = assertThrows(Exception.class, () -> ModelAssembler.assemble(dir));
    final Throwable cause = e.getCause();
    assertEquals(cause.getClass(), e.getClass());
    assertEquals("Assembled directory " + dir + " does not load: " + cause.getMessage(),
        e.getMessage());
  }

  @Test
  void testRejectsDuplicateTopLevelModel(@TempDir Path dir) throws IOException {
    final String duplicate = WORDPIECE_TOKENIZER_JSON.substring(0,
        WORDPIECE_TOKENIZER_JSON.length() - 1) + ",\"model\":{\"type\":\"Unigram\"}}";
    Files.writeString(dir.resolve("tokenizer.json"), duplicate);
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", ROWS));

    final InvalidFormatException exception = assertThrows(InvalidFormatException.class,
        () -> ModelAssembler.assemble(dir));
    assertEquals("Malformed tokenizer.json at offset 209: Field 'model' appears more than once",
        exception.getMessage());
  }

  @Test
  void testRejectsDuplicateModelType(@TempDir Path dir) throws IOException {
    final String duplicate = WORDPIECE_TOKENIZER_JSON.replace(
        "\"type\":\"WordPiece\"", "\"type\":\"WordPiece\",\"type\":\"Unigram\"");
    Files.writeString(dir.resolve("tokenizer.json"), duplicate);
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", ROWS));

    final InvalidFormatException exception = assertThrows(InvalidFormatException.class,
        () -> ModelAssembler.assemble(dir));
    assertEquals("Malformed tokenizer.json at offset 129: Field 'model.type' appears more than "
        + "once",
        exception.getMessage());
  }

  @Test
  void testRejectsDuplicateNormalizerLowercase(@TempDir Path dir) throws IOException {
    final String duplicate = WORDPIECE_TOKENIZER_JSON.replace(
        "\"lowercase\":true", "\"lowercase\":true,\"lowercase\":false");
    Files.writeString(dir.resolve("tokenizer.json"), duplicate);
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", ROWS));

    final InvalidFormatException exception = assertThrows(InvalidFormatException.class,
        () -> ModelAssembler.assemble(dir));
    assertEquals("Malformed tokenizer.json at offset 105: Field 'normalizer.lowercase' appears "
        + "more than once", exception.getMessage());
  }

  @Test
  void testRejectsNonBooleanNormalizerLowercase(@TempDir Path dir) throws IOException {
    final String malformed = WORDPIECE_TOKENIZER_JSON.replace(
        "\"lowercase\":true", "\"lowercase\":\"true\"");
    Files.writeString(dir.resolve("tokenizer.json"), malformed);
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", ROWS));

    final InvalidFormatException exception = assertThrows(InvalidFormatException.class,
        () -> ModelAssembler.assemble(dir));
    assertEquals("Malformed tokenizer.json at offset 88: Field 'normalizer.lowercase' must be a "
        + "boolean",
        exception.getMessage());
  }

  @Test
  void testRejectsDuplicateVocabularyTokenBeforeWritingFiles(@TempDir Path dir)
      throws IOException {
    final String duplicate = "{\"model\":{\"type\":\"WordPiece\",\"vocab\":"
        + "{\"[UNK]\":0,\"[UNK]\":1}}}";
    Files.writeString(dir.resolve("tokenizer.json"), duplicate);
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", new float[][] {{0f}, {1f}}));

    assertThrows(InvalidFormatException.class, () -> ModelAssembler.assemble(dir));
    assertFalse(Files.exists(dir.resolve("vocab.txt")));
    assertFalse(Files.exists(dir.resolve("tokenizer_config.json")));
  }

  @Test
  void testLoadsAModel2VecUnigramTokenizerWithoutASeparateModelFile(@TempDir Path dir)
      throws IOException {
    Files.writeString(dir.resolve("tokenizer.json"),
        "{\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
            + "{\"type\":\"Precompiled\",\"precompiled_charsmap\":\"\"},"
            + "{\"type\":\"Replace\",\"pattern\":{\"String\":\".\"},\"content\":\" . \"},"
            + "{\"type\":\"Replace\",\"pattern\":{\"Regex\":\"\\\\s+\"},\"content\":\" \"},"
            + "{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true}]},"
            + "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"▁\","
            + "\"prepend_scheme\":\"always\",\"split\":false},"
            + "\"model\":{\"type\":\"Unigram\",\"unk_id\":1,\"byte_fallback\":false,\"vocab\":["
            + "[\"[PAD]\",-10.0],[\"[UNK]\",-10.0],[\"▁hello\",-1.0],"
            + "[\"▁world\",-1.0],[\"▁\",-2.0],[\".\",-1.0]]}}");
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", new float[][] {
            {0f}, {0f}, {2f}, {4f}, {8f}, {16f}
        }));

    final ModelAssembler.Result result = ModelAssembler.assemble(dir);
    final StaticEmbeddingModel model = StaticEmbeddingModel.load(dir);

    assertEquals("Unigram", result.family());
    assertEquals(6, result.vocabularySize());
    assertEquals(7.5f, model.embed("hello world.")[0], 1e-6f);
  }

  @Test
  void testLoadsTheRealSentencePieceModelAfterItsFileIsPresent(@TempDir Path dir)
      throws IOException {
    // Assemble a SentencePiece directory around the bundled tiny model: once its .model file is
    // present the assembler only has to verify it loads.
    final byte[] modelBytes;
    try (InputStream in = getClass().getResourceAsStream("/opennlp/embeddings/tiny-unigram.model")) {
      modelBytes = in.readAllBytes();
    }
    Files.write(dir.resolve("sentencepiece.bpe.model"), modelBytes);
    Files.writeString(dir.resolve("config.json"), "{\"normalize\":false}");
    // A tokenizer.json whose vocab is the model's own poolable pieces, so the coverage check
    // passes; the matrix carries one row per piece.
    final SentencePieceTokenizer tokenizer =
        SentencePieceTokenizer.load(dir.resolve("sentencepiece.bpe.model"));
    final StringBuilder vocab = new StringBuilder("{\"model\":{\"type\":\"Unigram\",\"vocab\":[");
    int rows = 0;
    for (int id = 0; id < tokenizer.vocabularySize(); id++) {
      if (rows > 0) {
        vocab.append(',');
      }
      vocab.append('[').append(JsonStrings.quote(tokenizer.idToPiece(id)))
          .append(",-1.0]");
      rows++;
    }
    vocab.append("]}}");
    Files.writeString(dir.resolve("tokenizer.json"), vocab.toString());
    final float[][] matrix = new float[rows][2];
    SafetensorsTestFiles.write(dir.resolve("model.safetensors"),
        SafetensorsTestFiles.matrix("embeddings", matrix));

    final ModelAssembler.Result result = ModelAssembler.assemble(dir);
    assertEquals("SentencePiece", result.family());
    assertEquals(rows, result.vocabularySize());
    assertFalse(result.wroteVocabulary());
  }

}
