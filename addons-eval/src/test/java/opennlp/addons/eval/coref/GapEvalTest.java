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
package opennlp.addons.eval.coref;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import opennlp.addons.eval.EvalReport;
import opennlp.addons.eval.EvalRuns;
import opennlp.tools.coref.CorefAnnotator;
import opennlp.tools.coref.CorefMention;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnalyzer;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.LayerKey;
import opennlp.tools.postag.POSModel;
import opennlp.tools.postag.POSTagFormat;
import opennlp.tools.postag.POSTaggerAnnotator;
import opennlp.tools.postag.POSTaggerME;
import opennlp.tools.sentdetect.NewlineSentenceDetector;
import opennlp.tools.sentdetect.SentenceDetectorAnnotator;
import opennlp.tools.sentdetect.SentenceDetectorME;
import opennlp.tools.sentdetect.SentenceModel;
import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.TokenizerAnnotator;
import opennlp.tools.tokenize.TokenizerME;
import opennlp.tools.tokenize.TokenizerModel;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Scores pronoun resolution of the rule-based {@link CorefAnnotator} on GAP (Webster et al.,
 * TACL 2018) with every layer predicted by core's document annotators.
 *
 * <p>Data: {@code <eval root>/coref/gap/gap-development.tsv}, the development split of the
 * GAP release (Apache License 2.0): one snippet per row with a pronoun and two candidate
 * names, each with a coreference label. Models in the model directory: the
 * {@code opennlp-en-ud-ewt} sentence and token models of the 2.5.4 release,
 * {@code en-pos-maxent.bin} tagging in Penn format, the three {@code en-ner-*.bin} finders
 * and {@code en-chunker.bin}. A name counts as resolved when a non-pronoun mention of the
 * pronoun's chain overlaps its span.</p>
 *
 * <p>Reported: the F1 over both labels of every snippet, the F1 by the pronoun's gender and
 * their ratio, the paper's bias measure. The coref chapter reports 46.1 development F1 for the
 * CC BY ranker; the threshold is a regression floor for the rule-based resolver, and the TSV
 * report is the measurement.</p>
 */
class GapEvalTest {

  static final String DATASET = "gap";
  static final String DIRECTORY = "coref";
  static final String FILE = "gap-development.tsv";
  static final String SENTENCE_MODEL = "opennlp-en-ud-ewt-sentence-1.3-2.5.4.bin";
  static final String TOKEN_MODEL = "opennlp-en-ud-ewt-tokens-1.3-2.5.4.bin";
  static final String POS_MODEL = "en-pos-maxent.bin";
  static final Set<String> MASCULINE = Set.of("he", "his", "him");

  /** The F1 floor; the chapter's ranker figure is 0.461 on this split. */
  static final double MIN_F1 = 0.30;

  /** The columns a GAP row must have: ID through B-coref; the trailing URL may be absent. */
  static final int REQUIRED_COLUMNS = 10;

  /** The first row of the fixture file, split into its columns. */
  private static final String[] FIXTURE_ROW = {"fixture-1",
      "Mary Brown met John Smith in Paris. She smiled at him.", "She", "36", "Mary Brown", "0",
      "TRUE", "John Smith", "15", "FALSE", "https://example.org/fixture-1"};

  /** True positive, false positive and false negative counts of one group. */
  static final class Counts {
    int tp;
    int fp;
    int fn;

    /**
     * Counts one label.
     *
     * @param gold Whether the name is coreferent with the pronoun.
     * @param predicted Whether the resolver linked them.
     */
    void add(boolean gold, boolean predicted) {
      if (gold && predicted) {
        tp++;
      } else if (predicted) {
        fp++;
      } else if (gold) {
        fn++;
      }
    }

    /** {@return the F1 of the counts, {@code 0} when there is nothing to score} */
    double f1() {
      final double p = tp + fp == 0 ? 0 : (double) tp / (tp + fp);
      final double r = tp + fn == 0 ? 0 : (double) tp / (tp + fn);
      return p + r == 0 ? 0 : 2 * p * r / (p + r);
    }
  }

  /**
   * One GAP snippet: the text, the pronoun and the two candidate names with their labels.
   *
   * @param id The snippet identifier.
   * @param text The snippet text.
   * @param pronoun The pronoun as it appears in the text.
   * @param pronounSpan The pronoun's character span in the text.
   * @param a The span of name A.
   * @param aCoref Whether name A is coreferent with the pronoun.
   * @param b The span of name B.
   * @param bCoref Whether name B is coreferent with the pronoun.
   */
  record Snippet(String id, String text, String pronoun, Span pronounSpan, Span a,
      boolean aCoref, Span b, boolean bCoref) {

    /** {@return whether the pronoun is masculine} */
    boolean masculine() {
      return MASCULINE.contains(StringUtil.toLowerCase(pronoun));
    }
  }

  @Test
  void testRuleBasedPronounResolution() throws IOException {
    final Path file = EvalRuns.assumeFile(
        EvalRuns.DATA.dataset(DIRECTORY).resolve(DATASET).resolve(FILE));
    EvalRuns.assumeModels(SENTENCE_MODEL, TOKEN_MODEL, POS_MODEL);
    EvalRuns.assumeModels(CorefEvalModels.NER_MODELS);
    EvalRuns.assumeModels(CorefEvalModels.CHUNKER_MODEL);

    final DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new SentenceDetectorAnnotator(new SentenceDetectorME(
            new SentenceModel(EvalRuns.DATA.model(SENTENCE_MODEL)))))
        .add(new TokenizerAnnotator(new TokenizerME(
            new TokenizerModel(EvalRuns.DATA.model(TOKEN_MODEL)))))
        // The chunker and the mention detector read Penn tags; the tagger converts to UD by
        // default.
        .add(new POSTaggerAnnotator(new POSTaggerME(
            new POSModel(EvalRuns.DATA.model(POS_MODEL)), POSTagFormat.PENN)))
        .add(CorefEvalModels.entityAnnotator())
        .add(CorefEvalModels.chunkerAnnotator())
        .add(new CorefAnnotator())
        .build();
    EvalRuns.finish(DATASET, score(readSnippets(file), analyzer,
        "rules + en-ud-ewt + en-pos-maxent + en-ner + en-chunker"));
  }

  @Test
  void testFixtureSnippetsWithStandInModels(@TempDir Path root) throws IOException {
    final Path file = EvalRuns.fixtures(root).dataset(DIRECTORY).resolve(DATASET).resolve(FILE);
    final DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new SentenceDetectorAnnotator(new NewlineSentenceDetector()))
        .add(new TokenizerAnnotator(SimpleTokenizer.INSTANCE))
        .add(new POSTaggerAnnotator(new CorefStandIns.LexiconTagger()))
        .add(CorefStandIns.entityAnnotator(Map.of(
            "person", List.of(new String[] {"Mary", "Brown"}, new String[] {"John", "Smith"}),
            "location", List.<String[]>of(new String[] {"Paris"}))))
        .add(new CorefAnnotator())
        .build();
    final String model = "rules + stand-ins";
    // Every pronoun of the fixture has one name of its gender among the candidates.
    assertEquals(List.of(
        EvalReport.atLeast("f1", DATASET, model, 1.0, MIN_F1),
        EvalReport.atLeast("f1.masculine", DATASET, model, 1.0, EvalRuns.RECORDED),
        EvalReport.atLeast("f1.feminine", DATASET, model, 1.0, EvalRuns.RECORDED),
        EvalReport.atLeast("bias.feminine.over.masculine", DATASET, model, 1.0,
            EvalRuns.RECORDED),
        EvalReport.atLeast("snippets", DATASET, model, 3, 1.0)),
        score(readSnippets(file), analyzer, model));
  }

  @Test
  void testScoreCountsBothLabelsOfEverySnippet(@TempDir Path root) throws IOException {
    final List<Snippet> snippets = readSnippets(
        EvalRuns.fixtures(root).dataset(DIRECTORY).resolve(DATASET).resolve(FILE));
    // Snippet 1 (She): Mary Brown and the pronoun share a chain, so A is a true positive and
    // B a true negative. Snippet 2 (he): both names share the pronoun's chain, a true
    // positive for A and a false positive for B. Snippet 3 (his): the pronoun is in no chain,
    // so B is a false negative. Overall 2 true positives, 1 false positive and 1 false
    // negative give F1 2/3; masculine 1, 1, 1 give 0.5; feminine 1, 0, 0 give 1.
    final Map<String, List<Annotation<CorefMention>>> chains = Map.of(
        snippets.get(0).text(), List.of(
            mention(snippets.get(0).a(), 0, CorefMention.KIND_ENTITY),
            mention(snippets.get(0).b(), 1, CorefMention.KIND_ENTITY),
            mention(snippets.get(0).pronounSpan(), 0, CorefMention.KIND_PRONOUN)),
        snippets.get(1).text(), List.of(
            mention(snippets.get(1).a(), 0, CorefMention.KIND_ENTITY),
            mention(snippets.get(1).b(), 0, CorefMention.KIND_ENTITY),
            mention(snippets.get(1).pronounSpan(), 0, CorefMention.KIND_PRONOUN)),
        snippets.get(2).text(), List.of(
            mention(snippets.get(2).a(), 0, CorefMention.KIND_ENTITY),
            mention(snippets.get(2).b(), 0, CorefMention.KIND_ENTITY)));
    final DocumentAnalyzer analyzer = DocumentAnalyzer.builder()
        .add(new DocumentAnnotator() {
          @Override
          public Document annotate(Document document) {
            return document.with(CorefAnnotator.CHAINS, chains.get(document.text().toString()));
          }

          @Override
          public Set<LayerKey<?>> provides() {
            return Set.of(CorefAnnotator.CHAINS);
          }
        })
        .build();
    final List<EvalReport> reports = score(snippets, analyzer, "chains");
    assertEquals(2.0 / 3, reports.get(0).value(), 1e-12);
    assertEquals(0.5, reports.get(1).value(), 1e-12);
    assertEquals(1.0, reports.get(2).value(), 1e-12);
    assertEquals(2.0, reports.get(3).value(), 1e-12);
    assertEquals(3.0, reports.get(4).value());
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "2|it|Pronoun is not one of he, him, his, she, her, hers: it",
      "3|x|Pronoun-offset is not a number: x",
      "5|3|A-offset does not mark \"Mary Brown\" in the text: 3",
      "5|-1|A-offset does not mark \"Mary Brown\" in the text: -1",
      "8|999|B-offset does not mark \"John Smith\" in the text: 999",
      "6|yes|A-coref must be TRUE or FALSE: yes",
      "9|1|B-coref must be TRUE or FALSE: 1"})
  void testRejectsMalformedRows(int column, String value, String reason, @TempDir Path dir)
      throws IOException {
    final String[] row = FIXTURE_ROW.clone();
    row[column] = value;
    final Path file = gapFile(dir, String.join("\t", row));
    assertEquals(file + ", line 2: " + reason,
        assertThrows(InvalidFormatException.class, () -> readSnippets(file)).getMessage());
  }

  @Test
  void testRejectsShortRows(@TempDir Path dir) throws IOException {
    final Path file = gapFile(dir, String.join("\t", Arrays.copyOf(FIXTURE_ROW, 9)));
    assertEquals(file + ", line 2: expected at least 10 columns, found 9",
        assertThrows(InvalidFormatException.class, () -> readSnippets(file)).getMessage());
  }

  @Test
  void testOffsetsCountCodePoints(@TempDir Path dir) throws IOException {
    // The emoji before the names is one code point and two UTF-16 units.
    final String text = "\ud83d\ude00 Mary Brown met John Smith. She smiled.";
    final Path file = gapFile(dir, String.join("\t", "cp-1", text, "She", "29", "Mary Brown",
        "2", "TRUE", "John Smith", "17", "FALSE", ""));
    assertEquals(List.of(new Snippet("cp-1", text, "She", new Span(30, 33), new Span(3, 13),
        true, new Span(18, 28), false)), readSnippets(file));
  }

  /** {@return a GAP file holding the header and one row} */
  private static Path gapFile(Path dir, String row) throws IOException {
    final Path file = dir.resolve(FILE);
    Files.writeString(file, "ID\tText\tPronoun\tPronoun-offset\tA\tA-offset\tA-coref\tB"
        + "\tB-offset\tB-coref\tURL\n" + row + "\n", StandardCharsets.UTF_8);
    return file;
  }

  /** {@return a chains annotation} */
  private static Annotation<CorefMention> mention(Span span, int chain, String kind) {
    return new Annotation<>(span, new CorefMention(chain, kind, CorefMention.NO_ENTITY));
  }

  /**
   * Reads the snippets of a GAP file.
   *
   * @param file The GAP TSV file.
   * @return The snippets in file order.
   * @throws IOException Thrown if the file cannot be read.
   */
  static List<Snippet> readSnippets(Path file) throws IOException {
    final List<Snippet> snippets = new ArrayList<>();
    for (final String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      final String[] fields = StringUtil.split(line, '\t');
      if (fields.length < REQUIRED_COLUMNS || "ID".equals(fields[0])) {
        continue;
      }
      snippets.add(new Snippet(fields[0], fields[1], fields[2], span(fields[2], fields[3]),
          span(fields[4], fields[5]), Boolean.parseBoolean(fields[6]),
          span(fields[7], fields[8]), Boolean.parseBoolean(fields[9])));
    }
    return snippets;
  }

  /**
   * Resolves every snippet and scores both labels of each against the pronoun's chain.
   *
   * @param snippets The snippets.
   * @param analyzer The pipeline that turns a snippet text into a document with the
   *                 {@link CorefAnnotator#CHAINS} layer.
   * @param model The model name for the reports.
   * @return The reports: overall F1, F1 by gender, their ratio and the snippet count.
   */
  static List<EvalReport> score(List<Snippet> snippets, DocumentAnalyzer analyzer,
      String model) {
    assertTrue(!snippets.isEmpty(), "no GAP snippets to score");
    final Counts all = new Counts();
    final Counts masculine = new Counts();
    final Counts feminine = new Counts();
    for (final Snippet snippet : snippets) {
      final List<Annotation<CorefMention>> chains =
          analyzer.analyze(snippet.text()).get(CorefAnnotator.CHAINS);
      int chain = -1;
      for (final Annotation<CorefMention> mention : chains) {
        if (mention.span().getStart() == snippet.pronounSpan().getStart()
            && mention.span().getEnd() == snippet.pronounSpan().getEnd()) {
          chain = mention.value().chain();
        }
      }
      final Counts gender = snippet.masculine() ? masculine : feminine;
      for (final Counts counts : new Counts[] {all, gender}) {
        counts.add(snippet.aCoref(), linked(chains, chain, snippet.a()));
        counts.add(snippet.bCoref(), linked(chains, chain, snippet.b()));
      }
    }
    final double bias = masculine.f1() == 0 ? 0 : feminine.f1() / masculine.f1();
    return List.of(
        EvalReport.atLeast("f1", DATASET, model, all.f1(), MIN_F1),
        EvalReport.atLeast("f1.masculine", DATASET, model, masculine.f1(), EvalRuns.RECORDED),
        EvalReport.atLeast("f1.feminine", DATASET, model, feminine.f1(), EvalRuns.RECORDED),
        EvalReport.atLeast("bias.feminine.over.masculine", DATASET, model, bias,
            EvalRuns.RECORDED),
        EvalReport.atLeast("snippets", DATASET, model, snippets.size(), 1.0));
  }

  /** {@return the character span of a GAP field from its text and offset columns} */
  private static Span span(String text, String offset) {
    final int start = Integer.parseInt(offset);
    return new Span(start, start + text.length());
  }

  /** {@return whether a non-pronoun mention of the chain overlaps the name} */
  private static boolean linked(List<Annotation<CorefMention>> chains, int chain, Span name) {
    if (chain < 0) {
      return false;
    }
    for (final Annotation<CorefMention> mention : chains) {
      if (mention.value().chain() == chain && mention.span().intersects(name)
          && !CorefMention.KIND_PRONOUN.equals(mention.value().kind())) {
        return true;
      }
    }
    return false;
  }
}
