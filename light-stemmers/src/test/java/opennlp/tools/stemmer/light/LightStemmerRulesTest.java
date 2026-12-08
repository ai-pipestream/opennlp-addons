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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.tools.stemmer.Stemmer;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks the rules of each stemmer on chosen words: the endings each rule removes, the order in
 * which the rules apply, the minimum word lengths and the accented letters each stemmer folds.
 */
class LightStemmerRulesTest {

  /**
   * One word per row, with the configuration from {@link LightStemmerFixtures#STEMMERS}.
   *
   * @param fixture The stemmer configuration.
   * @param word    The input word.
   * @param stem    The expected stem.
   */
  @ParameterizedTest(name = "{0}: {1} -> {2}")
  @CsvSource(textBlock = """
      # S-stemmer: ies to y unless after a or e, es to e unless after a, e or o, s unless after
      # u or s; words of fewer than three letters stay
      en-minimal, flies, fly
      en-minimal, aies, aies
      en-minimal, boxes, boxe
      en-minimal, toes, toes
      en-minimal, trees, trees
      en-minimal, cats, cat
      en-minimal, glass, glass
      en-minimal, bus, bus
      en-minimal, is, is
      en-minimal, ies, ies
      # Finnish: case endings, the clitic -kin, -dellinen, double k, p and t; four letters at least
      fi-light, talo, talo
      fi-light, taloissa, talo
      fi-light, talossakin, talo
      fi-light, päivää, paiv
      fi-light, kaupungeissa, kaupung
      fi-light, hyvyydellinen, hyvyy
      fi-light, ostettu, ostetu
      fi-light, kukkia, kukk
      # French light: plural -x and -s, derivational suffixes, then the final normalization
      fr-light, chevaux, cheval
      fr-light, travaux, traval
      fr-light, beaux, beau
      fr-light, rapidement, rapid
      fr-light, administrativement, administratif
      fr-light, justificatrice, justifi
      fr-light, personnelle, person
      fr-light, complète, complet
      fr-light, aromatique, aromat
      fr-light, faiblesse, faibl
      fr-light, patinage, patin
      fr-light, ritualisation, rituel
      fr-light, nationalisation, national
      # French minimal: -aux to -al, then -s, -r, -e, -é and a doubled letter; six letters at least
      fr-minimal, chevaux, cheval
      fr-minimal, maisons, maison
      fr-minimal, chanter, chant
      fr-minimal, journées, journ
      fr-minimal, aimée, aimée
      # German light: umlauts and other accents fold, then two passes of endings
      de-light, häusern, haus
      de-light, kindern, kind
      de-light, tages, tag
      de-light, festes, fest
      de-light, schönsten, schon
      de-light, gärten, gart
      de-light, haus, haus
      # German minimal: umlauts fold, -nen, -en, -se, -es, -er, then one of n, e, s, r
      de-minimal, häuser, haus
      de-minimal, frauen, frau
      de-minimal, kindes, kind
      de-minimal, hunde, hund
      de-minimal, bäume, baum
      de-minimal, katzen, katz
      de-minimal, haus, haus
      # Hungarian: accents fold, then case, possessive and plural endings
      hu-light, ház, haz
      hu-light, házakban, haz
      hu-light, kertben, kert
      hu-light, könyvek, konyv
      hu-light, almát, alm
      hu-light, városokat, varos
      hu-light, embereknek, ember
      # Italian: plural and gender vowels, -ie, -he, -ii, -hi; six letters at least
      it-light, ragazzi, ragazz
      it-light, amiche, amic
      it-light, banche, banc
      it-light, arance, aranc
      it-light, gatti, gatti
      it-light, città, città
      # Norwegian Bokmaal: -het, -ende, -st and the shared noun endings, not Nynorsk -ane or -ande
      no-light-bokmaal, bilens, bil
      no-light-bokmaal, husene, hus
      no-light-bokmaal, kaker, kak
      no-light-bokmaal, sovende, sov
      no-light-bokmaal, billigst, billig
      no-light-bokmaal, gutane, gutan
      no-light-bokmaal, sovande, sovand
      # Norwegian Nynorsk: -heita, -leiken, -ande, -ane, not Bokmaal -st
      no-light-nynorsk, hemmelegheita, hemmeleg
      no-light-nynorsk, tryggleiken, trygg
      no-light-nynorsk, sovande, sov
      no-light-nynorsk, gutane, gut
      no-light-nynorsk, billigst, billigst
      # Norwegian minimal: noun plurals and the genitive -s only
      no-minimal-bokmaal, bilens, bil
      no-minimal-bokmaal, husene, hus
      no-minimal-bokmaal, kaker, kak
      no-minimal-bokmaal, gutar, gutar
      no-minimal-bokmaal, hus, hus
      no-minimal-nynorsk, gutar, gut
      no-minimal-nynorsk, gutane, gut
      # Portuguese: plural forms, -mente, feminine forms and the final vowel; accents fold last
      pt-light, doutores, doutor
      pt-light, homens, homem
      pt-light, papéis, papel
      pt-light, normais, normal
      pt-light, lençóis, lencol
      pt-light, barris, barril
      pt-light, cães, cao
      pt-light, rapidamente, rapid
      pt-light, menininha, menininh
      pt-light, gostosa, gostos
      pt-light, leitora, leitor
      pt-light, gatos, gato
      # Russian: case endings, then a final soft sign, i or double n
      ru-light, книгами, книг
      ru-light, домами, дом
      ru-light, столов, стол
      ru-light, водой, вод
      ru-light, мать, мат
      # Spanish light: accents fold, then -o, -a, -e or a plural; five letters at least
      es-light, chicas, chic
      es-light, corteses, cortes
      es-light, veces, vez
      es-light, perros, perr
      es-light, niños, niñ
      es-light, árbol, arbol
      es-light, casa, casa
      # Spanish minimal: invariant words, irregular plurals, then the plural rules
      es-minimal, crisis, crisis
      es-minimal, lunes, lunes
      es-minimal, análisis, analisis
      es-minimal, clubes, club
      es-minimal, contrarrelojes, contrarreloj
      es-minimal, contrarreloj, contrarreloj
      es-minimal, jerseis, jersey
      es-minimal, jerséis, jersey
      es-minimal, abundantes, abundante
      es-minimal, voces, voz
      es-minimal, camión, camion
      es-minimal, parques, parque
      es-minimal, maniquís, maniqui
      es-minimal, escáneres, escaner
      es-minimal, leyes, ley
      es-minimal, bambúes, bambu
      es-minimal, jabalíes, jabali
      es-minimal, reses, res
      es-minimal, brandis, brandy
      es-minimal, casas, casa
      es-minimal, luz, luz
      # Swedish light: genitive -s, then one pass of endings; letters with accents stay
      sv-light, flickorna, flick
      sv-light, bilens, bil
      sv-light, jaktkarlarne, jaktkarl
      sv-light, känslorna, känsl
      sv-light, lärarens, lär
      sv-light, hemligheten, hemlig
      # Swedish minimal: noun plural endings only
      sv-minimal, pojkarna, pojk
      sv-minimal, lärare, lär
      sv-minimal, hästen, häst
      """)
  void testRule(String fixture, String word, String stem) {
    assertEquals(stem, LightStemmerFixtures.STEMMERS.get(fixture).stem(word).toString());
  }

  /**
   * A Norwegian stemmer for both written standards removes the endings of either.
   *
   * @param word    The input word.
   * @param light   The expected light stem.
   * @param minimal The expected minimal stem.
   */
  @ParameterizedTest(name = "{0} -> {1}, {2}")
  @CsvSource({
      "sovende, sov, sovend",
      "sovande, sov, sovand",
      "billigst, billig, billigst",
      "gutane, gut, gut",
      "gutar, gut, gut",
      "hemmeligheten, hemmelig, hemmelighet",
      "hemmelegheita, hemmeleg, hemmelegheit"
  })
  void testNorwegianBothStandards(String word, String light, String minimal) {
    final Stemmer both = new NorwegianLightStemmer(NorwegianVariety.BOKMAAL,
        NorwegianVariety.NYNORSK);
    assertEquals(light, both.stem(word).toString());
    assertEquals(minimal, new NorwegianMinimalStemmer(NorwegianVariety.NYNORSK,
        NorwegianVariety.BOKMAAL).stem(word).toString());
  }
}
