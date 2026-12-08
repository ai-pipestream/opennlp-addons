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

package opennlp.tools.noise;

import java.text.Normalizer;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Tests scoring of word cores outside ASCII: clean sentences in many languages, damaged
 * words per script, combining marks, decomposed text, and the per-script limits of the
 * vowel and letter-digit signals.
 */
public class StructuralNoiseScorerScriptTest {

  private final StructuralNoiseScorer scorer = new StructuralNoiseScorer();

  /**
   * @return A language name and a clean sentence in that language.
   */
  static Stream<Arguments> cleanSentences() {
    return Stream.of(
        Arguments.of("French",
            "L'été dernier, nous sommes allés à Besançon où l'œuvre de Courbet nous a ému."),
        Arguments.of("German",
            "Die Straße über den Fluss führt nach Österreich, wo die Bäckerei früh öffnet."),
        Arguments.of("Spanish", "¿Dónde está el niño? ¡Mañana iremos a la playa!"),
        Arguments.of("Portuguese", "A canção não começou às três horas da manhã."),
        Arguments.of("Vietnamese", "Tiếng Việt là ngôn ngữ chính thức của Việt Nam."),
        Arguments.of("Polish", "W Szczebrzeszynie chrząszcz brzmi w trzcinie."),
        Arguments.of("Czech", "Strč prst skrz krk, řekl učitel."),
        Arguments.of("Turkish", "Işık ılık süt içtiği için çok mutluydu."),
        Arguments.of("Azerbaijani", "Bakı Azərbaycanın paytaxtıdır."),
        Arguments.of("Danish", "Brødrene købte æbler på torvet i Århus."),
        Arguments.of("Greek", "Η Ελλάδα είναι μια όμορφη χώρα με πολλά νησιά."),
        Arguments.of("Greek capitals", "ΚΑΛΗΜΕΡΑ ΑΠΟ ΤΗΝ ΑΘΗΝΑ"),
        Arguments.of("Russian", "Здравствуйте, мы встретились в Москве в четверг."),
        Arguments.of("Ukrainian", "Їжак їсть яблуко, а ґава сидить на гілці біля ґанку."),
        Arguments.of("Ukrainian apostrophe", "Мені п\u02BCять років, я їм м\u2019ясо."),
        Arguments.of("Belarusian", "Я ўбачыў воўка ў лесе."),
        Arguments.of("Serbian", "Београд је главни град Србије."),
        Arguments.of("Kazakh", "Қазақстан Республикасының астанасы Астана."),
        Arguments.of("Georgian", "საქართველო ლამაზი ქვეყანაა, გვფრცქვნი."),
        Arguments.of("Armenian", "Հայաստանը գեղեցիկ երկիր է։"),
        Arguments.of("Arabic", "اللغة العربية جميلة جدا، وأنا أحب القراءة كل يوم."),
        Arguments.of("Arabic tatweel", "مرح\u0640\u0640\u0640\u0640\u0640\u0640با بكم"),
        Arguments.of("Persian", "من می\u200Cخواهم فارسی یاد بگیرم."),
        Arguments.of("Hebrew", "שלום עולם, היום יום יפה מאוד."),
        Arguments.of("Hebrew with points", "שָׁלוֹם עֲלֵיכֶם"),
        Arguments.of("Hindi", "हिन्दी भारत की आधिकारिक भाषाओं में से एक है।"),
        Arguments.of("Bengali", "আমি বাংলায় গান গাই।"),
        Arguments.of("Tamil", "தமிழ் ஒரு பழமையான மொழி."),
        Arguments.of("Amharic", "ኢትዮጵያ ውብ አገር ናት።"),
        Arguments.of("Thai", "ภาษาไทยเป็นภาษาราชการของประเทศไทย"),
        Arguments.of("Chinese", "我今天去了北京，天气很好。"),
        Arguments.of("Chinese with numbers", "2024年5月3日我们开会，我有3个苹果和5个橘子。"),
        Arguments.of("Japanese", "東京は日本の首都です。2024年5月3日に会いましょう。"),
        Arguments.of("Korean", "안녕하세요, 저는 학생입니다. 오늘은 2024년 5월 3일입니다."));
  }

  /**
   * Clean prose in other scripts and in Latin with diacritics produces no noise.
   *
   * @param language The language.
   * @param sentence The sentence.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("cleanSentences")
  void testCleanSentencesProduceNoNoise(String language, String sentence) {
    assertEquals(List.of(), scorer.score(sentence, List.of()), language);
  }

  /**
   * @return A script name, a damaged word, and its expected severity and score.
   */
  static Stream<Arguments> damagedWords() {
    return Stream.of(
        // Vowelless and a run of seven consonants.
        Arguments.of("Latin consonants with diacritics", "żźćńłśż",
            NoiseSpan.SEVERITY_GIBBERISH, 0.5),
        Arguments.of("Latin accented repeat", "ééééé", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Vietnamese repeat", "đđđđ", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Greek consonants", "σφξψκλμ", NoiseSpan.SEVERITY_GIBBERISH, 0.5),
        Arguments.of("Greek repeat", "αααα", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Cyrillic consonants", "бвгджзк", NoiseSpan.SEVERITY_GIBBERISH, 0.5),
        Arguments.of("Cyrillic repeat", "щщщщ", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Cyrillic digits", "п0р1с2т3", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Arabic repeat", "ببببب", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Arabic-Indic digits", "ب١ت٢ث٣ج٤", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Hebrew repeat", "שששש", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Devanagari repeat", "कककक", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Devanagari digits", "क1ख2ग3घ4", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Thai repeat", "กกกกก", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Han repeat", "啊啊啊啊", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Hiragana repeat", "ああああ", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Hangul jamo repeat", "ㅋㅋㅋㅋ", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Hangul digits", "가1나2다3라4", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        // Vowelless, a repeat run and letter-digit alternation together.
        Arguments.of("Cyrillic three signals", "жжжж1ж2ж3ж", NoiseSpan.SEVERITY_GIBBERISH,
            0.75));
  }

  /**
   * Damaged words of every script are reported over their whole core.
   *
   * @param script The script.
   * @param word The damaged word.
   * @param severity The expected severity.
   * @param score The expected score.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("damagedWords")
  void testDamagedWordsAreReported(String script, String word, String severity,
                                   double score) {
    final String text = "« " + word + " »";
    assertEquals(List.of(new NoiseSpan(new Span(2, 2 + word.length()), severity, score)),
        scorer.score(text, List.of()), script);
  }

  /**
   * A combining mark belongs to the letter before it: four marked consonants are four
   * letters, below the five a vowelless core needs, and a fifth reaches it.
   */
  @Test
  void testCombiningMarksAreNotLetters() {
    assertEquals(List.of(), scorer.score("b\u0301c\u0301d\u0301f\u0301", List.of()));
    final String five = "b\u0301c\u0301d\u0301f\u0301g\u0301";
    assertEquals(List.of(new NoiseSpan(new Span(0, 10), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score(five, List.of()));
  }

  /** A combining mark does not end a run of equal letters or of consonants. */
  @Test
  void testCombiningMarksDoNotBreakRuns() {
    assertEquals(List.of(new NoiseSpan(new Span(0, 8), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("b\u0301b\u0301b\u0301b\u0301", List.of()));
    assertEquals(List.of(new NoiseSpan(new Span(0, 12), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("as\u030Ctr\u030Cchmf\u0301o", List.of()));
  }

  /**
   * A letter with a mark and the same letter without one are different letters, so they do
   * not form a run.
   */
  @Test
  void testMarkedAndUnmarkedLettersDiffer() {
    assertEquals(List.of(), scorer.score("aáaa", List.of()));
    assertEquals(List.of(), scorer.score("aa\u0301aa", List.of()));
  }

  /**
   * @return Words in composed form whose decomposed form must score alike.
   */
  static Stream<String> composedWords() {
    return Stream.of("Ελλάδα", "ééééé", "Österreich", "żźćńłśż", "Tiếng", "ўбачыў",
        "Їжак", "đđđđ", "ΆΆΆΆ");
  }

  /**
   * Composed and decomposed forms of a word produce the same severity and score.
   *
   * @param composed The word in normalization form C.
   */
  @ParameterizedTest
  @MethodSource("composedWords")
  void testDecomposedTextScoresLikeComposedText(String composed) {
    final String decomposed = Normalizer.normalize(composed, Normalizer.Form.NFD);
    final List<NoiseSpan> fromComposed = scorer.score(composed, List.of());
    final List<NoiseSpan> fromDecomposed = scorer.score(decomposed, List.of());
    assertEquals(fromComposed.size(), fromDecomposed.size(), composed);
    for (int i = 0; i < fromComposed.size(); i++) {
      assertEquals(fromComposed.get(i).severity(), fromDecomposed.get(i).severity());
      assertEquals(fromComposed.get(i).score(), fromDecomposed.get(i).score());
    }
  }

  /**
   * Accented, fullwidth and other vowel letters count as vowels: each of these words has
   * five or more letters and no other vowel, so it would be vowelless otherwise.
   *
   * @param word A word whose only vowels have such forms.
   */
  @ParameterizedTest
  @ValueSource(strings = {"bcdfgé", "ＨＥＬＬＯ", "ｓｔｒｅｎｇｔｈ", "Bjørn", "træls", "kıtlık",
      "şəhər", "pstrąg", "Thượng"})
  void testVowelFormsCountAsVowels(String word) {
    assertEquals(List.of(), scorer.score(word, List.of()), word);
  }

  /** Fullwidth consonants are consonants: a fullwidth vowelless word is damaged. */
  @Test
  void testFullwidthConsonantsAreConsonants() {
    assertEquals(List.of(new NoiseSpan(new Span(0, 5), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("ｂｃｄｆｇ", List.of()));
  }

  /**
   * The vowel signals apply only to Latin, Greek and Cyrillic. Georgian has vowel letters
   * but long consonant clusters, and a Latin acronym inside Chinese text is not a Latin
   * word, while the same acronym alone is.
   */
  @Test
  void testVowelSignalsApplyOnlyToLatinGreekAndCyrillic() {
    assertEquals(List.of(), scorer.score("გვფრცქვნი", List.of()));
    assertEquals(List.of(), scorer.score("使用HTTPS协议", List.of()));
    assertEquals(List.of(new NoiseSpan(new Span(0, 5), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("HTTPS", List.of()));
  }

  /**
   * Scripts written without spaces between words hold whole clauses in one token, where
   * digits between letters are ordinary, so the letter-digit signal skips such cores.
   *
   * @param text Text in Chinese, Japanese or Thai with digits between letters.
   */
  @ParameterizedTest
  @ValueSource(strings = {"2024年12月31日", "第3章第2節第1項", "ราคา150บาท3ชิ้น5วัน"})
  void testUnspacedScriptsSkipTheLetterDigitSignal(String text) {
    assertEquals(List.of(), scorer.score(text, List.of()), text);
  }

  /** Runs compare letters after lowercase mapping, in every cased script. */
  @Test
  void testRunsCompareLowercaseLetters() {
    assertEquals(List.of(new NoiseSpan(new Span(0, 4), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("ЖжЖж", List.of()));
    assertEquals(List.of(new NoiseSpan(new Span(0, 4), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("ΣσΣσ", List.of()));
  }

  /**
   * Core length counts code points, while spans stay UTF-16 offsets: two supplementary
   * letters are too short to score, four equal ones are a run.
   */
  @Test
  void testCoreLengthCountsCodePoints() {
    assertEquals(List.of(), scorer.score("𠀀𠀀", List.of()));
    final String text = "😀 𠀀𠀀𠀀𠀀 end";
    assertEquals(List.of(new NoiseSpan(new Span(3, 11), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score(text, List.of()));
  }

  /**
   * Format characters such as the soft hyphen, the zero width joiner and the Arabic
   * tatweel join or stretch letters without separating them.
   */
  @Test
  void testFormatCharactersDoNotSeparateLetters() {
    assertEquals(List.of(new NoiseSpan(new Span(0, 6), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("bcd\u00ADfg", List.of()));
    assertEquals(List.of(new NoiseSpan(new Span(0, 7), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("ب\u0640ب\u0640ب\u0640ب", List.of()));
    assertEquals(List.of(), scorer.score("\u0640\u0640\u0640\u0640\u0640", List.of()));
  }

  /**
   * A symbol outside ASCII ends a run and is not a letter, as an ASCII symbol is: five
   * consonants next to an emoji are damaged like five consonants next to a number sign.
   */
  @Test
  void testSymbolsOutsideAsciiActLikeAsciiSymbols() {
    assertEquals(List.of(new NoiseSpan(new Span(0, 6), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("bcdfg#", List.of()));
    assertEquals(List.of(new NoiseSpan(new Span(0, 7), NoiseSpan.SEVERITY_DAMAGED, 0.5)),
        scorer.score("bcdfg😀", List.of()));
  }

  /**
   * A Latin letter next to a Cyrillic letter is damage: OCR and keyboard mistakes put
   * look-alike letters from the other alphabet into a word.
   *
   * @param word A word mixing Latin and Cyrillic letters.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      // Latin P before Cyrillic.
      "P\u043E\u0441\u0441\u0438\u044F",
      // Latin M and o before Cyrillic.
      "Mo\u0441\u043A\u0432\u0430",
      // Latin K in Kyiv.
      "K\u0438\u0457\u0432",
      // Latin a inside Cyrillic.
      "\u0441a\u043C\u043E\u043B\u0451\u0442",
      // Latin capital M before Cyrillic capitals.
      "M\u041E\u0421\u041A\u0412\u0410"})
  void testLatinNextToCyrillicIsDamaged(String word) {
    assertEquals(List.of(new NoiseSpan(new Span(0, word.length()), NoiseSpan.SEVERITY_DAMAGED,
        0.5)), scorer.score(word, List.of()), word);
  }

  /**
   * Scripts mixed across a separator, Latin with Greek, and Latin or Cyrillic with Han or
   * kana are ordinary in product codes, abbreviations, transliterations and science.
   *
   * @param word A clean token mixing scripts.
   */
  @ParameterizedTest
  @ValueSource(strings = {"IT-компания", "SMS-сообщение", "USB-порт", "Wi-Fi-роутер",
      "e-mail-адрес", "iPhone\u2019ом", "Т-34", "МиГ-29", "ВАЗ-2107", "COVID-19",
      "Kyiv/Київ", "Moskva/Москва", "TGFβ1", "NFκB", "IL-1β", "αvβ3", "μmol", "T恤",
      "卡拉OK", "iPhone手机", "Tシャツ"})
  void testMixedScriptsInRealTextStayClean(String word) {
    assertEquals(List.of(), scorer.score(word, List.of()), word);
  }

  /**
   * @return A core holding the replacement character, and its expected severity and score.
   */
  static Stream<Arguments> replacementCharacters() {
    return Stream.of(
        Arguments.of("caf\uFFFD", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("Stra\uFFFD\uFFFDe", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("数据\uFFFD\uFFFD丢失", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        Arguments.of("\uFFFD\uFFFD\uFFFD", NoiseSpan.SEVERITY_DAMAGED, 0.5),
        // Vowelless as well.
        Arguments.of("bcdfg\uFFFD", NoiseSpan.SEVERITY_GIBBERISH, 0.5));
  }

  /**
   * U+FFFD REPLACEMENT CHARACTER marks bytes a decoder could not read, so a core that
   * holds it is damaged.
   *
   * @param core The core.
   * @param severity The expected severity.
   * @param score The expected score.
   */
  @ParameterizedTest
  @MethodSource("replacementCharacters")
  void testReplacementCharacterIsDamage(String core, String severity, double score) {
    final String text = "(" + core + ")";
    assertEquals(List.of(new NoiseSpan(new Span(1, 1 + core.length()), severity, score)),
        scorer.score(text, List.of()), core);
  }

  /** A replacement character in a core below the minimum length is not scored. */
  @Test
  void testShortCoreWithReplacementCharacterIsNotScored() {
    assertEquals(List.of(), scorer.score("\uFFFD a\uFFFD (\uFFFD\uFFFD)", List.of()));
  }

  /** The OCR repair runs on cores outside ASCII too. */
  @Test
  void testRepairAppliesToCoresOutsideAscii() {
    final StructuralNoiseScorer withDictionary =
        new StructuralNoiseScorer(Set.of("möglich")::contains);
    assertEquals(List.of(new NoiseSpan(new Span(0, 8), NoiseSpan.SEVERITY_MISSPELLED, 0.9)),
        withDictionary.score("rnöglich", List.of()));
    assertEquals(List.of(), withDictionary.score("Möglich", List.of()));
  }
}
