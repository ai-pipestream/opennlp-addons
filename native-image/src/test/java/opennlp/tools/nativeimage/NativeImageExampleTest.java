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

package opennlp.tools.nativeimage;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.ml.AlgorithmType;
import opennlp.tools.tokenize.TokenSample;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.tokenize.TokenizerFactory;
import opennlp.tools.tokenize.TokenizerME;
import opennlp.tools.tokenize.TokenizerModel;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.ObjectStreamUtils;
import opennlp.tools.util.Parameters;
import opennlp.tools.util.TrainingParameters;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the examples of the native image chapter in the manual: the Java example on the JVM, and
 * the metadata example against the shipped metadata.
 */
public class NativeImageExampleTest {

  /** The model file name of the chapter example. */
  private static final String MODEL_FILE = "opennlp-en-ud-ewt-tokens-1.3-2.5.4.bin";

  /** The metadata example in the section "What the metadata registers". */
  private static final String METADATA_EXAMPLE = """
      {
        "reflection": [
          {
            "type": "opennlp.tools.tokenize.TokenizerFactory",
            "methods": [{"name": "<init>", "parameterTypes": []}]
          },
          {
            "type": "opennlp.tools.tokenize.WhitespaceTokenizer",
            "methods": [{"name": "<init>", "parameterTypes": []}],
            "fields": [{"name": "INSTANCE"}]
          }
        ]
      }
      """;

  private static final String[] SAMPLES = {
      "Pierre Vinken<SPLIT>, 61 years old<SPLIT>, will join the board<SPLIT>.",
      "Mr<SPLIT>. Vinken is chairman of Elsevier N.V.<SPLIT>, the Dutch publishing group<SPLIT>.",
      "Rudolph Agnew<SPLIT>, 55 years old<SPLIT>, was named a director<SPLIT>.",
      "The board met on Monday<SPLIT>, and it agreed<SPLIT>.",
      "Prices rose<SPLIT>, sales fell<SPLIT>, and costs held<SPLIT>."};

  /**
   * Trains a small tokenizer model, so that the example can load a real model file.
   *
   * @return The model.
   * @throws IOException Thrown if training fails.
   */
  private static TokenizerModel trainModel() throws IOException {
    final List<TokenSample> samples = new ArrayList<>();
    for (String sample : SAMPLES) {
      samples.add(TokenSample.parse(sample, TokenSample.DEFAULT_SEPARATOR_CHARS));
    }
    final TrainingParameters parameters = new TrainingParameters();
    parameters.put(Parameters.ALGORITHM_PARAM, AlgorithmType.MAXENT.getAlgorithmType());
    parameters.put(Parameters.ITERATIONS_PARAM, 50);
    parameters.put(Parameters.CUTOFF_PARAM, 0);
    return TokenizerME.train(ObjectStreamUtils.createObjectStream(samples),
        new TokenizerFactory("eng", null, true), parameters);
  }

  @Test
  void testLoadingAModelFromAFile(@TempDir Path models) throws IOException {
    trainModel().serialize(models.resolve(MODEL_FILE));
    final Path modelFile = models.resolve(MODEL_FILE);

    // the example in the section "Building an image", after its first line
    TokenizerModel model;
    try (InputStream in = Files.newInputStream(modelFile)) {
      model = new TokenizerModel(in);
    }
    Tokenizer tokenizer = new TokenizerME(model);
    String[] tokens = tokenizer.tokenize("Pierre Vinken, 61 years old, will join the board.");

    assertArrayEquals(new String[] {"Pierre", "Vinken", ",", "61", "years", "old", ",", "will",
        "join", "the", "board", "."}, tokens);
  }

  @Test
  void testMetadataExampleMatchesTheShippedEntries() throws IOException {
    final ShippedMetadata example = ShippedMetadata.parse(METADATA_EXAMPLE);
    final ShippedMetadata shipped = ShippedMetadata.load();
    assertEquals(Set.of(TokenizerFactory.class.getName(), WhitespaceTokenizer.class.getName()),
        example.types());
    for (String type : example.types()) {
      assertEquals(shipped.constructors(type), example.constructors(type), type);
      assertEquals(shipped.fields(type), example.fields(type), type);
    }
  }
}
