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
package opennlp.geo.dev;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NaturalEarthGeneratorTest {
  private static final JsonMapper JSON = JsonMapper.builder().build();
  private static final NaturalEarthGenerator.Countries COUNTRIES =
      NaturalEarthGenerator.Countries.of(JSON.readTree("""
          [{"properties":{"ADM0NAME":"United States of America","ADM0_A3":"USA","ISO_A2":"US"}},
           {"properties":{"ADM0NAME":"Kosovo","ADM0_A3":"KOS","ISO_A2":"-99"}}]
          """));
  @TempDir Path temporary;

  private NaturalEarthGenerator generator() {
    return new NaturalEarthGenerator(COUNTRIES);
  }

  private static ObjectNode feature() {
    return (ObjectNode) JSON.readTree("""
        {"properties":{"NE_ID":7,"NAME":"Zürich","NAMEASCII":"Zurich",
          "NAMEALT":"Zarich|ZURICH|Zuerich|東京", "ISO_A2":"CH", "ADM1NAME":"Zürich",
          "POP_MAX":-99,"WIKIDATAID":"Q72","GEONAMESID":2657896.0},
         "geometry":{"type":"Point","coordinates":[8.5417,47.3769]}}
        """);
  }

  @Test void derivesNamesCoordinatesAndIdentifiers() {
    var generator = generator();
    assertEquals("naturalearth;7;Zurich;Zuerich;47.37690;8.54170;CH;Zurich;0;CITY;"
        + "wikidata=Q72|geonames=2657896", generator.row(feature()));
    assertEquals(1, generator.count("alt_dropped_damaged"));
    assertEquals(1, generator.count("alt_dropped_nonascii"));
  }

  @Test void knownRepairsRemainAuditable() {
    var input = feature();
    var properties = (ObjectNode) input.path("properties");
    properties.put("NE_ID", 1159112843L).put("NAME", "Sdid Bouzid")
        .put("NAMEASCII", "Sdid Bouzid").put("NAMEALT", "EdDamer")
        .put("ADM0NAME", "Tunisia").put("ADM1NAME", "MUdenine");
    var generator = generator();
    assertTrue(generator.row(input).contains(";Sidi Bouzid;Ed Damer;"));
    assertEquals(1, generator.count("name_corrected"));
    assertEquals(1, generator.count("adm1_repaired"));
    assertEquals(1, generator.count("alt_repaired"));
    assertThrows(IllegalArgumentException.class, generator::validateRepairs);
  }

  @Test void fallsBackToAsciiAndOmitsUnverifiedContainment() {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("NAME", "東京").put("NAMEASCII", "Tokyo")
        .put("NAMEALT", "").put("ADM1NAME", "Unknown?").put("ISO_A2", "-99");
    var generator = generator();
    assertTrue(generator.row(input).contains(";Tokyo;;47.37690;8.54170;;;0;"));
    assertEquals(1, generator.count("name_fallback"));
    assertEquals(1, generator.count("adm1_omitted_damaged"));
  }

  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "S\u00e3o Paulo;S|Sampa;Sao Paulo;Sampa;1",
      "Le\u00f3n;Le|Leon de los Aldamas;Leon;Leon de los Aldamas;1",
      "Fez;Fes|F;Fez;Fes;1",
      "Antwerpen;Antwerp;Antwerpen;Antwerp;0",
      "Santa Rosa de Copan;Santa Rosa;Santa Rosa de Copan;Santa Rosa;0"})
  void dropsAnAlternateThatCutsTheNameInsideAWord(String name, String alternates,
      String derivedName, String keptAlternates, int dropped) {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("NAME", name).put("NAMEASCII", derivedName)
        .put("NAMEALT", alternates);
    var generator = generator();
    assertTrue(generator.row(input).startsWith(
        "naturalearth;7;" + derivedName + ";" + keptAlternates + ";"));
    assertEquals(dropped, generator.count("alt_dropped_damaged"));
  }

  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "Fez;NAME_FR;F\u00e8s;Fes|F-s;Fes;1",
      "N'Djamena;NAME_FR;N'Djam\u00e9na;N'Djam-na|Ndjamena;Ndjamena;1",
      "Mexico City;NAME_ES;Ciudad de M\u00e9xico;Ciudad de M|Ciudad de Mexico;Ciudad de Mexico;1",
      "Sao Luis;NAME_PT;S\u00e3o Lu\u00eds;Grande S|Grande Sao Luis;Grande Sao Luis;1",
      "Maykop;NAME_FR;Ma\u00efkop;Majkop;Majkop;0",
      "Milan;NAME_HU;Milan\u00f3;Milano;Milano;0"})
  void dropsAnAlternateThatDamagesAnAccentedSpellingOfThePlace(String name, String field,
      String spelling, String alternates, String keptAlternates, int dropped) {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("NAME", name).put("NAMEASCII", name)
        .put(field, spelling).put("NAMEALT", alternates);
    var generator = generator();
    assertTrue(generator.row(input).startsWith(
        "naturalearth;7;" + name + ";" + keptAlternates + ";"));
    assertEquals(dropped, generator.count("alt_dropped_damaged"));
  }

  @ParameterizedTest
  @CsvSource(delimiter = ';', value = {
      "USA;''", "usa;''", "UK;''", "United States of America;''",
      "South Orkney Islands, UK;''", "Kosovo;''", "Columbus, Ohio;Columbus, Ohio"})
  void dropsAnAlternateThatNamesACountry(String alternate, String keptAlternates) {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("NAME", "McMurdo Station")
        .put("NAMEASCII", "McMurdo Station").put("NAMEALT", "").put("NAMEPAR", alternate);
    var generator = generator();
    assertTrue(generator.row(input).startsWith(
        "naturalearth;7;McMurdo Station;" + keptAlternates + ";"));
    assertEquals(keptAlternates.isEmpty() ? 1 : 0, generator.count("alt_dropped_country"));
  }

  @Test void dropsAnAuditedDamagedAlternateWithoutAVerifiedSpelling() {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("NAME", "Algiers").put("NAMEASCII", "Algiers")
        .put("NAMEALT", "El Djazacr|Alger");
    var generator = generator();
    assertTrue(generator.row(input).startsWith("naturalearth;7;Algiers;Alger;"));
    assertEquals(1, generator.count("alt_dropped_damaged"));
    var stale = assertThrows(IllegalArgumentException.class, generator::validateRepairs);
    assertFalse(stale.getMessage().contains("DROP:El Djazacr"));
    assertTrue(stale.getMessage().contains("DROP:El Djazasr"));
  }

  @ParameterizedTest
  @ValueSource(strings = {"Bad;Name", "Bad|Name", "Bad\nName", "Bad\rName", "Bad?", "BadName"})
  void rejectsUnreviewedNameDamageOrRecordInjection(String name) {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("NAME", name).put("NAMEASCII", name);
    assertThrows(IllegalArgumentException.class, () -> generator().row(input));
  }

  @ParameterizedTest
  @ValueSource(strings = {"[181,0]", "[0,91]", "[0]", "[null,0]", "[0,\"bad\"]"})
  void rejectsInvalidCoordinates(String coordinates) {
    var input = feature();
    ((ObjectNode) input.path("geometry")).set("coordinates", JSON.readTree(coordinates));
    assertThrows(IllegalArgumentException.class, () -> generator().row(input));
  }

  @ParameterizedTest
  @ValueSource(strings = {"Q", "Q1|geonames=3", "Q١"})
  void rejectsInvalidExternalIdentifier(String identifier) {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("WIKIDATAID", identifier);
    assertThrows(IllegalArgumentException.class, () -> generator().row(input));
  }

  @Test void rejectsFractionalIdsAndDuplicateRows() {
    var input = feature();
    ((ObjectNode) input.path("properties")).put("GEONAMESID", 2.5);
    assertThrows(IllegalArgumentException.class, () -> generator().row(input));
    var generator = generator();
    generator.row(feature());
    assertThrows(IllegalArgumentException.class, () -> generator.row(feature()));
  }

  @Test void foldingAndCaseAnomaliesUseCharacters() {
    assertEquals("AEroskobing Thorshofn Lodz ss - '", NaturalEarthGenerator.fold(
        "Ærøskøbing Þórshöfn Łódź ß \u2013 \u2019").text());
    assertEquals("A B C", NaturalEarthGenerator.collapse(" A\u00a0B\u2003 C "));
    assertFalse(NaturalEarthGenerator.corrupted("Fort McPherson"));
    assertFalse(NaturalEarthGenerator.corrupted("KwaZulu-Natal"));
    assertTrue(NaturalEarthGenerator.corrupted("Fort McPHerson"));
  }

  @Test void roundsTheActualCoordinateValueToFivePlaces() {
    var input = feature();
    ((ObjectNode) input.path("geometry")).set("coordinates",
        JSON.readTree("[103.910005,-0.000001]"));
    assertTrue(generator().row(input).contains(";-0.00000;103.91000;"));
  }

  @Test void outputIsIndependentOfDefaultLocale() {
    Locale previous = Locale.getDefault();
    try {
      Locale.setDefault(Locale.forLanguageTag("tr-TR"));
      assertTrue(generator().row(feature()).contains("47.37690;8.54170"));
    } finally {
      Locale.setDefault(previous);
    }
  }

  @Test void failedRefreshDoesNotOverwriteExistingTable() throws Exception {
    Path input = temporary.resolve("input.json");
    Path output = temporary.resolve("output.txt");
    Files.writeString(input, "{\"features\":[" + feature() + "]}");
    Files.writeString(output, "previous reviewed table");
    assertThrows(IllegalArgumentException.class, () -> NaturalEarthGenerator.generate(input, output));
    assertEquals("previous reviewed table", Files.readString(output));
  }
}
