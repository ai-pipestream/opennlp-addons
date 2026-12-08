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

package opennlp.tools.coref;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.ml.maxent.GISModel;
import opennlp.tools.ml.model.Context;
import opennlp.tools.util.InvalidFormatException;

/**
 * Checks what a serialized {@link CorefModel} records in its manifest, the ranking flag
 * and the contextual token-vector dimension, and that a model read back is paired only
 * with a token encoder of that dimension.
 */
public class CorefModelTest {

  private static final String MANIFEST = "manifest.properties";
  private static final String RANKING = "coref.ranking";
  private static final String DIMENSION = "coref.tokenVectorDimension";

  /** A pair model that scores every option one half. */
  private static GISModel pairModel() {
    return new GISModel(new Context[0], new String[0],
        new String[] {SieveResolver.LINK, SieveResolver.APART});
  }

  private static byte[] serialized(CorefModel model) throws IOException {
    final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    model.serialize(bytes);
    return bytes.toByteArray();
  }

  /**
   * Rewrites one manifest property of a serialized model.
   *
   * @param model The serialized model.
   * @param key The property.
   * @param value The new value, or {@code null} to remove the property.
   * @return The serialized model with the changed manifest.
   */
  private static byte[] withManifest(byte[] model, String key, String value)
      throws IOException {
    final ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (ZipInputStream in = new ZipInputStream(new ByteArrayInputStream(model));
         ZipOutputStream zip = new ZipOutputStream(out)) {
      ZipEntry entry;
      while ((entry = in.getNextEntry()) != null) {
        byte[] bytes = in.readAllBytes();
        if (MANIFEST.equals(entry.getName())) {
          final Properties manifest = new Properties();
          manifest.load(new ByteArrayInputStream(bytes));
          if (value == null) {
            manifest.remove(key);
          } else {
            manifest.setProperty(key, value);
          }
          final ByteArrayOutputStream changed = new ByteArrayOutputStream();
          manifest.store(changed, null);
          bytes = changed.toByteArray();
        }
        zip.putNextEntry(new ZipEntry(entry.getName()));
        zip.write(bytes);
        zip.closeEntry();
      }
    }
    return out.toByteArray();
  }

  private static TokenVectors encoder(int dimension) {
    return new TokenVectors() {
      /** {@inheritDoc} */
      @Override
      public int dimension() {
        return dimension;
      }

      /** {@inheritDoc} */
      @Override
      public float[][] vectors(String[] tokens) {
        return new float[tokens.length][dimension];
      }
    };
  }

  private static CorefAnnotator annotator(CorefModel model, TokenVectors encoder) {
    return new CorefAnnotator(Set.of("person"), Set.of("organization"), model,
        CorefAnnotator.DEFAULT_THRESHOLD, null, encoder);
  }

  @ParameterizedTest
  @CsvSource({"true, 0", "false, 0", "true, 3", "false, 768"})
  void testManifestRoundTripsRankingAndDimension(boolean ranking, int dimension)
      throws IOException {
    final CorefModel model = new CorefModel(new ByteArrayInputStream(serialized(
        new CorefModel("eng", pairModel(), ranking, dimension, Map.of()))));
    Assertions.assertEquals(ranking, model.isRanking());
    Assertions.assertEquals(dimension, model.getTokenVectorDimension());
    Assertions.assertEquals("eng", model.getLanguage());
  }

  /**
   * The dimension a model was trained with travels in its manifest, so a model read
   * back refuses a token encoder of any other dimension, and the lack of one.
   */
  @Test
  void testModelReadBackRequiresAnEncoderOfItsDimension() throws IOException {
    final CorefModel contextual = new CorefModel(new ByteArrayInputStream(serialized(
        new CorefModel("eng", pairModel(), true, 2, Map.of()))));
    final CorefModel plain = new CorefModel(new ByteArrayInputStream(serialized(
        new CorefModel("eng", pairModel(), true, 0, Map.of()))));

    Assertions.assertDoesNotThrow(() -> annotator(contextual, encoder(2)));
    Assertions.assertEquals("encoder dimension 3 does not match model dimension 2",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> annotator(contextual, encoder(3))).getMessage());
    Assertions.assertEquals("model requires a token encoder of dimension 2",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new CorefAnnotator(contextual)).getMessage());
    Assertions.assertEquals("model was trained without a token encoder",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> annotator(plain, encoder(2))).getMessage());
  }

  /** A manifest edited to disagree with the encoder is caught the same way. */
  @Test
  void testEditedManifestDimensionMustMatchTheEncoder() throws IOException {
    final byte[] edited = withManifest(serialized(
        new CorefModel("eng", pairModel(), true, 2, Map.of())), DIMENSION, "4");
    final CorefModel model = new CorefModel(new ByteArrayInputStream(edited));

    Assertions.assertEquals(4, model.getTokenVectorDimension());
    Assertions.assertEquals("encoder dimension 2 does not match model dimension 4",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> annotator(model, encoder(2))).getMessage());
  }

  @ParameterizedTest
  @CsvSource(nullValues = "null", value = {
      "-1, Coreference model requires a non-negative token-vector dimension",
      "null, Coreference model requires a non-negative token-vector dimension",
      "two, 'Coreference model has an invalid token-vector dimension: two'",
      "'', 'Coreference model has an invalid token-vector dimension: '",
      "2147483648, 'Coreference model has an invalid token-vector dimension: 2147483648'"})
  void testRejectsManifestWithInvalidDimension(String value, String message)
      throws IOException {
    final byte[] edited = withManifest(serialized(
        new CorefModel("eng", pairModel(), true, 2, Map.of())), DIMENSION, value);
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new CorefModel(new ByteArrayInputStream(edited)));
    Assertions.assertInstanceOf(InvalidFormatException.class, e.getCause());
    Assertions.assertEquals(message, e.getCause().getMessage());
  }

  /**
   * The ranking flag decides how the annotator links, so a value other than
   * {@code true} or {@code false} is a damaged model, not a pair classifier.
   */
  @ParameterizedTest
  @ValueSource(strings = {"yes", "1", "TRUE ", ""})
  void testRejectsManifestWithInvalidRankingFlag(String value) throws IOException {
    final byte[] edited = withManifest(serialized(
        new CorefModel("eng", pairModel(), true, 0, Map.of())), RANKING, value);
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new CorefModel(new ByteArrayInputStream(edited)));
    Assertions.assertInstanceOf(InvalidFormatException.class, e.getCause());
    Assertions.assertEquals("Coreference model has an invalid ranking flag: " + value,
        e.getCause().getMessage());
  }

  @Test
  void testRejectsManifestWithoutRankingFlag() throws IOException {
    final byte[] edited = withManifest(serialized(
        new CorefModel("eng", pairModel(), true, 0, Map.of())), RANKING, null);
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new CorefModel(new ByteArrayInputStream(edited)));
    Assertions.assertEquals("Coreference model has an invalid ranking flag: null",
        e.getCause().getMessage());
  }
}
