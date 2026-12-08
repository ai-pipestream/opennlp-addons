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

package opennlp.tools.stemmer.light;

import java.io.IOException;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.DocumentAnnotatorProvider;
import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.stemmer.StemmerAnnotator;
import opennlp.tools.stemmer.StemmerFactory;
import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.TokenizerAnnotator;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.ext.Providers;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the examples of the manual chapter "Light and minimal stemmers". Each test holds the
 * code of one example, so a change here must change the chapter too.
 */
class LightStemmerUsageExampleTest {

  /** Section "Light and minimal stemmers": a stemmer is its own factory. */
  @Test
  void testOverview() {
    final StemmerFactory factory = new GermanLightStemmer();
    final Stemmer stemmer = factory.newStemmer();
    assertEquals("haus", stemmer.stem("Häusern").toString());
  }

  /** Section "Case, accents and code points". */
  @Test
  void testInputForms() {
    final Stemmer german = new GermanLightStemmer();
    assertEquals("haus", german.stem("HÄUSERN").toString());
    assertEquals("haus", german.stem("ha\u0308usern").toString());

    final Stemmer english = new EnglishMinimalStemmer();
    assertEquals("xs", english.stem("xs").toString());
    assertEquals("\uD835\uDC31s", english.stem("\uD835\uDC31s").toString());
  }

  /** Section "English". */
  @Test
  void testEnglish() {
    final Stemmer stemmer = new EnglishMinimalStemmer();
    assertEquals("pony", stemmer.stem("ponies").toString());
    assertEquals("boxe", stemmer.stem("boxes").toString());
    assertEquals("toes", stemmer.stem("toes").toString());
    assertEquals("glass", stemmer.stem("glass").toString());
  }

  /** Section "Finnish". */
  @Test
  void testFinnish() {
    final Stemmer stemmer = new FinnishLightStemmer();
    assertEquals("talo", stemmer.stem("taloissa").toString());
    assertEquals("talo", stemmer.stem("talossakin").toString());
    assertEquals("paiv", stemmer.stem("päivää").toString());
  }

  /** Section "French". */
  @Test
  void testFrench() {
    final Stemmer light = new FrenchLightStemmer();
    assertEquals("cheval", light.stem("chevaux").toString());
    assertEquals("rapid", light.stem("rapidement").toString());
    assertEquals("national", light.stem("nationalisation").toString());

    final Stemmer minimal = new FrenchMinimalStemmer();
    assertEquals("cheval", minimal.stem("chevaux").toString());
    assertEquals("journ", minimal.stem("journées").toString());
    assertEquals("nationalisation", minimal.stem("nationalisation").toString());
  }

  /** Section "German". */
  @Test
  void testGerman() {
    final Stemmer light = new GermanLightStemmer();
    assertEquals("haus", light.stem("Häusern").toString());
    assertEquals("schon", light.stem("schönsten").toString());

    final Stemmer minimal = new GermanMinimalStemmer();
    assertEquals("haus", minimal.stem("Häuser").toString());
    assertEquals("schonst", minimal.stem("schönsten").toString());
  }

  /** Section "Hungarian". */
  @Test
  void testHungarian() {
    final Stemmer stemmer = new HungarianLightStemmer();
    assertEquals("haz", stemmer.stem("házakban").toString());
    assertEquals("ember", stemmer.stem("embereknek").toString());
    assertEquals("konyv", stemmer.stem("könyvek").toString());
  }

  /** Section "Italian". */
  @Test
  void testItalian() {
    final Stemmer stemmer = new ItalianLightStemmer();
    assertEquals("ragazz", stemmer.stem("ragazzi").toString());
    assertEquals("amic", stemmer.stem("amiche").toString());
    assertEquals("gatti", stemmer.stem("gatti").toString());
  }

  /** Section "Norwegian". */
  @Test
  void testNorwegian() {
    final Stemmer bokmaal = new NorwegianLightStemmer(NorwegianVariety.BOKMAAL);
    assertEquals("hemmelig", bokmaal.stem("hemmeligheten").toString());
    assertEquals("gutan", bokmaal.stem("gutane").toString());

    final Stemmer nynorsk = new NorwegianLightStemmer(NorwegianVariety.NYNORSK);
    assertEquals("gut", nynorsk.stem("gutane").toString());
    assertEquals("trygg", nynorsk.stem("tryggleiken").toString());

    final Stemmer minimal =
        new NorwegianMinimalStemmer(NorwegianVariety.BOKMAAL, NorwegianVariety.NYNORSK);
    assertEquals("hus", minimal.stem("husene").toString());
    assertEquals("gut", minimal.stem("gutar").toString());
  }

  /** Section "Portuguese". */
  @Test
  void testPortuguese() {
    final Stemmer stemmer = new PortugueseLightStemmer();
    assertEquals("doutor", stemmer.stem("doutores").toString());
    assertEquals("lencol", stemmer.stem("lençóis").toString());
    assertEquals("gostos", stemmer.stem("gostosa").toString());
  }

  /** Section "Russian". */
  @Test
  void testRussian() {
    final Stemmer stemmer = new RussianLightStemmer();
    assertEquals("книг", stemmer.stem("книгами").toString());
    assertEquals("стол", stemmer.stem("столов").toString());
  }

  /** Section "Spanish". */
  @Test
  void testSpanish() {
    final Stemmer light = new SpanishLightStemmer();
    assertEquals("chic", light.stem("chicas").toString());
    assertEquals("vez", light.stem("veces").toString());

    final Stemmer minimal = new SpanishMinimalStemmer();
    assertEquals("chica", minimal.stem("chicas").toString());
    assertEquals("jersey", minimal.stem("jerséis").toString());
    assertEquals("crisis", minimal.stem("crisis").toString());
  }

  /** Section "Swedish". */
  @Test
  void testSwedish() {
    final Stemmer light = new SwedishLightStemmer();
    assertEquals("flick", light.stem("flickorna").toString());
    assertEquals("hemlig", light.stem("hemligheten").toString());

    final Stemmer minimal = new SwedishMinimalStemmer();
    assertEquals("flick", minimal.stem("flickorna").toString());
    assertEquals("hemlighet", minimal.stem("hemligheten").toString());
  }

  /**
   * Section "Choosing a stemmer by name".
   *
   * @throws IOException Thrown if the provider cannot create the annotator.
   */
  @Test
  void testProvider() throws IOException {
    final ProviderSpec spec = ProviderSpec.of(Map.of(
        "algorithm", "norwegian-light", "variety", "nynorsk"));
    final DocumentAnnotator stems = Providers.of(DocumentAnnotatorProvider.class)
        .select(spec)
        .create(spec);
    final Document document = new TokenizerAnnotator(SimpleTokenizer.INSTANCE)
        .annotate(Document.of("Gutane song om tryggleiken."));
    final List<String> stemmed = stems.annotate(document).get(StemmerAnnotator.STEMS).stream()
        .map(Annotation::value)
        .toList();
    assertEquals(List.of("gut", "song", "om", "trygg", "."), stemmed);
  }
}
