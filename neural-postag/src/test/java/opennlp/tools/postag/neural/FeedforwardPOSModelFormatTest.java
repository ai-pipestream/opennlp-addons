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

package opennlp.tools.postag.neural;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import opennlp.tools.util.Sequence;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Keeps the model reader honest about every format version it reads. The test
 * resources hold one model per version, written when the version was current:
 * {@code feedforward-ffpt-1.bin} in {@code ONLP-FFPT-1}, without word vectors, and
 * {@code feedforward-ffpt-2.bin} in {@code ONLP-FFPT-2}, with the pretrained vector
 * block. Both must keep loading and tagging exactly as they did when written.
 *
 * <p>Both models were trained on four copies of the sentences
 * {@code The/DT dog/NN barks/VBZ ./.}, {@code Dogs/NNS bark/VBP at/IN 2/CD cats/NNS ./.}
 * and {@code A/DT cat/NN sleeps/VBZ ./.} with
 * {@code new Settings(4, 8, 40, 8, 0.05, 0.0, 0.0, 1, 1, 17L)}. The vectors of the
 * {@code ONLP-FFPT-2} model were {@code {length / 8, (first char % 7) / 7}} for every
 * training word and for the lexicon word {@code puppies}.</p>
 */
class FeedforwardPOSModelFormatTest {

  private static final String FFPT_1 = "feedforward-ffpt-1.bin";
  private static final String FFPT_2 = "feedforward-ffpt-2.bin";

  /** The probability tolerance, far below any change a reader defect would cause. */
  private static final double TOLERANCE = 1e-12;

  /**
   * Reads a model resource.
   *
   * @param resource The resource name next to this class.
   * @return The resource bytes.
   * @throws IOException If reading fails.
   */
  private static byte[] bytes(String resource) throws IOException {
    try (InputStream in = FeedforwardPOSModelFormatTest.class.getResourceAsStream(resource)) {
      assertNotNull(in, resource);
      return in.readAllBytes();
    }
  }

  /**
   * Loads a model resource.
   *
   * @param resource The resource name next to this class.
   * @return The loaded model.
   * @throws IOException If reading or loading fails.
   */
  private static FeedforwardPOSModel load(String resource) throws IOException {
    return FeedforwardPOSModel.load(new ByteArrayInputStream(bytes(resource)));
  }

  /**
   * Each resource carries the format marker of its version and loads with the tag
   * inventory and vector block it was written with.
   *
   * @param resource The resource name.
   * @param marker The format marker the file starts with.
   * @param pretrained Whether the model carries the pretrained vector block.
   * @throws IOException If reading or loading fails.
   */
  @ParameterizedTest
  @CsvSource({FFPT_1 + ", ONLP-FFPT-1, false", FFPT_2 + ", ONLP-FFPT-2, true"})
  void testFormatVersion(String resource, String marker, boolean pretrained)
      throws IOException {
    assertEquals(marker,
        new DataInputStream(new ByteArrayInputStream(bytes(resource))).readUTF());
    final FeedforwardPOSModel model = load(resource);
    assertEquals(pretrained, model.usesPretrainedVectors());
    assertArrayEquals(new String[] {"DT", "NN", "VBZ", ".", "NNS", "VBP", "IN", "CD"},
        model.tags());
  }

  /**
   * {@return sentences with the tags and probabilities each model assigned to them
   * when it was written}
   */
  private static Stream<Arguments> taggings() {
    return Stream.of(
        Arguments.of(FFPT_1, List.of("The", "dog", "barks", "."),
            List.of("DT", "NN", "VBZ", "."),
            new double[] {0.9998952528259922, 0.999988004647612, 0.9999743355395586,
                0.9999999856355462}),
        Arguments.of(FFPT_1, List.of("Puppies", "bark", "at", "3", "cats", "."),
            List.of("NNS", "VBP", "IN", "CD", "NNS", "."),
            new double[] {0.9946413813481512, 0.9922850655899181, 0.9555122001573557,
                0.99419153622308, 0.9993949314962026, 0.999686634374482}),
        Arguments.of(FFPT_1, List.of("A", "wug", "sleeps"),
            List.of("DT", "NN", "VBZ"),
            new double[] {0.9957221512942952, 0.8149690190563879, 0.9974388024366038}),
        Arguments.of(FFPT_2, List.of("The", "dog", "barks", "."),
            List.of("DT", "NN", "VBZ", "."),
            new double[] {0.9999662216508253, 0.9999543588989765, 0.999896246347942,
                0.9999682451008668}),
        Arguments.of(FFPT_2, List.of("Puppies", "bark", "at", "3", "cats", "."),
            List.of("NNS", "VBP", "IN", "CD", "NNS", "."),
            new double[] {0.9883160354923765, 0.9968044904807217, 0.9906077989844297,
                0.9366878520757213, 0.9988211145202843, 0.9994056130508734}),
        Arguments.of(FFPT_2, List.of("A", "wug", "sleeps"),
            List.of("DT", "VBP", "VBZ"),
            new double[] {0.9983385465296573, 0.7481127728527543, 0.865050841179586}));
  }

  /**
   * A loaded model tags known words, unknown words and the lexicon word
   * {@code puppies} with the tags and probabilities it produced when written.
   *
   * @param resource The resource name.
   * @param sentence The tokens.
   * @param tags The expected tags.
   * @param probabilities The expected per-token probabilities.
   * @throws IOException If reading or loading fails.
   */
  @ParameterizedTest
  @MethodSource("taggings")
  void testTagging(String resource, List<String> sentence, List<String> tags,
      double[] probabilities) throws IOException {
    final FeedforwardPOSTagger tagger = new FeedforwardPOSTagger(load(resource));
    final String[] tokens = sentence.toArray(String[]::new);
    assertArrayEquals(tags.toArray(String[]::new), tagger.tag(tokens));
    final Sequence sequence = tagger.topKSequences(tokens)[0];
    assertEquals(tags, sequence.getOutcomes());
    assertArrayEquals(probabilities, sequence.getProbs(), TOLERANCE);
  }

  /**
   * While this release still writes a format version, saving a model loaded from it
   * reproduces the file byte for byte.
   *
   * @param resource The resource name.
   * @throws IOException If reading, loading or saving fails.
   */
  @ParameterizedTest
  @CsvSource({FFPT_1, FFPT_2})
  void testSavingReproducesTheFile(String resource) throws IOException {
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    load(resource).serialize(out);
    assertArrayEquals(bytes(resource), out.toByteArray());
  }
}
