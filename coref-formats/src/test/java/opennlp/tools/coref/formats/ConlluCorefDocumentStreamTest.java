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

package opennlp.tools.coref.formats;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.coref.CorefAnnotator;
import opennlp.tools.coref.CorefMention;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.Layers;
import opennlp.tools.formats.conllu.ConlluTagset;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.Span;
import opennlp.tools.util.WhitespaceMode;

public class ConlluCorefDocumentStreamTest {

  /** Two documents: nested and rich entity brackets, a speaker, a multiword range. */
  private static final String CONLLU = """
      # newdoc id = doc1
      # sent_id = doc1-1
      # speaker = Ann
      1\tByron\tByron\tPROPN\tNNP\t_\t2\tnsubj\t_\tEntity=(1)
      2\tmet\tmeet\tVERB\tVBD\t_\t0\troot\t_\t_
      3\this\the\tPRON\tPRP$\t_\t4\tnmod:poss\t_\tEntity=(2-person-new(1)
      4\tmother\tmother\tNOUN\tNN\t_\t2\tobj\t_\tEntity=2)|SpaceAfter=No
      5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

      # sent_id = doc1-2
      1-2\tShe's\t_\t_\t_\t_\t_\t_\t_\t_
      1\tShe\tshe\tPRON\tPRP\t_\t3\tnsubj\t_\tEntity=(2)
      2\t's\tbe\tAUX\tVBZ\t_\t3\tcop\t_\t_
      3\thome\thome\tNOUN\tNN\t_\t0\troot\t_\tSpaceAfter=No
      4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

      # newdoc id = doc2
      1\tAcme\tAcme\tPROPN\tNNP\t_\t2\tnsubj\t_\tEntity=(7)
      2\tgrew\tgrow\tVERB\tVBD\t_\t0\troot\t_\tSpaceAfter=No
      3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_
      """;

  private ConlluCorefDocumentStream stream(String conllu, ConlluTagset tagset)
      throws IOException {
    return new ConlluCorefDocumentStream(
        () -> new ByteArrayInputStream(conllu.getBytes(StandardCharsets.UTF_8)), tagset);
  }

  @Test
  void testReadsDocumentsWithLayersAndGoldChains() throws IOException {
    try (ConlluCorefDocumentStream stream = stream(CONLLU, ConlluTagset.X)) {
      final Document first = stream.read();
      Assertions.assertEquals("Byron met his mother.\nShe 's home.", first.text());
      Assertions.assertEquals(List.of("Byron met his mother.", "She 's home."),
          first.get(Layers.SENTENCES).stream().map(Annotation::value).toList());
      Assertions.assertEquals(List.of("Byron", "met", "his", "mother", ".", "She", "'s",
          "home", "."), first.get(Layers.TOKENS).stream().map(Annotation::value).toList());
      Assertions.assertEquals(List.of("NNP", "VBD", "PRP$", "NN", ".", "PRP", "VBZ", "NN",
          "."), first.get(Layers.POS_TAGS).stream().map(Annotation::value).toList());
      Assertions.assertEquals(List.of(new Annotation<>(new Span(0, 21), "Ann")),
          first.get(CorefAnnotator.SPEAKERS));

      final List<Annotation<CorefMention>> chains = first.get(CorefAnnotator.GOLD_CHAINS);
      Assertions.assertEquals(List.of("Byron", "his mother", "his", "She"),
          chains.stream().map(a -> first.text().subSequence(
              a.span().getStart(), a.span().getEnd()).toString()).toList());
      Assertions.assertEquals(List.of(0, 1, 0, 1),
          chains.stream().map(a -> a.value().chain()).toList());
      Assertions.assertEquals(CorefMention.KIND_GOLD, chains.get(0).value().kind());

      final Document second = stream.read();
      Assertions.assertEquals("Acme grew.", second.text());
      Assertions.assertFalse(second.layers().contains(CorefAnnotator.SPEAKERS));
      Assertions.assertEquals(1, second.get(CorefAnnotator.GOLD_CHAINS).size());
      Assertions.assertNull(stream.read());

      stream.reset();
      Assertions.assertEquals("Byron met his mother.\nShe 's home.", stream.read().text());
    }
  }

  @Test
  void testUniversalTagsetReadsTheUposColumn() throws IOException {
    try (ConlluCorefDocumentStream stream = stream(CONLLU, ConlluTagset.U)) {
      Assertions.assertEquals("PROPN",
          stream.read().get(Layers.POS_TAGS).get(0).value());
    }
  }

  @Test
  void testFileWithoutNewdocIsOneDocument() throws IOException {
    final String single = "1\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\tEntity=(3)\n";
    try (ConlluCorefDocumentStream stream = stream(single, ConlluTagset.X)) {
      Assertions.assertEquals("Acme", stream.read().text());
      Assertions.assertNull(stream.read());
    }
  }

  @Test
  void testSpaceAfterRequiresTheExactMiscKey() throws IOException {
    final String conllu = "1\tAcme\tAcme\tPROPN\tNNP\t_\t2\tnsubj\t_\tNotSpaceAfter=No\n"
        + "2\tgrew\tgrow\tVERB\tVBD\t_\t0\troot\t_\t_\n";
    try (ConlluCorefDocumentStream stream = stream(conllu, ConlluTagset.X)) {
      Assertions.assertEquals("Acme grew", stream.read().text());
    }
  }

  @Test
  void testMultiwordTokenSpaceAfterAppliesAfterItsLastWord() throws IOException {
    final String conllu = "1-2\twon't\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
        + "1\two\twill\tAUX\tMD\t_\t0\troot\t_\t_\n"
        + "2\tn't\tnot\tPART\tRB\t_\t1\tadvmod\t_\t_\n"
        + "3\t.\t.\tPUNCT\t.\t_\t1\tpunct\t_\t_\n";
    try (ConlluCorefDocumentStream stream = stream(conllu, ConlluTagset.X)) {
      final Document document = stream.read();
      Assertions.assertEquals("wo n't.", document.text());
      Assertions.assertEquals(List.of(new Span(0, 2), new Span(3, 6), new Span(6, 7)),
          document.get(Layers.TOKENS).stream().map(Annotation::span).toList());
    }
  }

  /**
   * A UTF-8 file may open with a byte order mark; the reader drops it, so the first line
   * is read as the comment or word line it is.
   */
  @ParameterizedTest
  @ValueSource(strings = {
      "\uFEFF# newdoc id = d1\n1\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\tEntity=(3)\n",
      "\uFEFF1\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\tEntity=(3)\n"
  })
  void testIgnoresLeadingByteOrderMark(String conllu) throws IOException {
    try (ConlluCorefDocumentStream stream = stream(conllu, ConlluTagset.X)) {
      final Document document = stream.read();
      Assertions.assertEquals("Acme", document.text());
      Assertions.assertEquals(List.of(new Span(0, 4)),
          document.get(CorefAnnotator.GOLD_CHAINS).stream().map(Annotation::span).toList());
      Assertions.assertNull(stream.read());
      stream.reset();
      Assertions.assertEquals("Acme", stream.read().text());
    }
  }

  @Test
  void testSkipsEmptyNodeRows() throws IOException {
    final String emptyNode = "0.1\thad\thave\tAUX\tVBD\t_\t_\t_\t_\t_\n"
        + "1\tspoke\tspeak\tVERB\tVBD\t_\t0\troot\t_\t_\n"
        + "1.1\thad\thave\tAUX\tVBD\t_\t_\t_\t_\t_\n";
    try (ConlluCorefDocumentStream stream = stream(emptyNode, ConlluTagset.X)) {
      final Document document = stream.read();
      Assertions.assertEquals("spoke", document.text());
      Assertions.assertEquals(List.of("spoke"),
          document.get(Layers.TOKENS).stream().map(Annotation::value).toList());
    }
  }

  /**
   * CorefUD puts entity brackets on empty nodes as well as on words. A bracket that
   * opens on an empty node starts its mention at the next word, one that closes there
   * ends it at the previous word, and a mention without a word of its own, such as a
   * dropped subject, has no text and stays out of the gold layer.
   */
  @Test
  void testEntityBracketsOnEmptyNodesBoundTheMentionsTheyCover() throws IOException {
    final String conllu = """
        1\tAnn\tAnn\tPROPN\tNNP\t_\t2\tnsubj\t_\tEntity=(e1)
        2\tsaw\tsee\tVERB\tVBD\t_\t0\troot\t_\t_
        2.1\t_\t_\t_\t_\t_\t_\t_\t_\tEntity=(e2
        3\tthe\tthe\tDET\tDT\t_\t4\tdet\t_\t_
        4\tdog\tdog\tNOUN\tNN\t_\t2\tobj\t_\tEntity=e2)|SpaceAfter=No
        5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

        1\tIt\tit\tPRON\tPRP\t_\t2\tnsubj\t_\tEntity=(e2
        1.1\t_\t_\t_\t_\t_\t_\t_\t_\tEntity=e2)
        2\tbarked\tbark\tVERB\tVBD\t_\t0\troot\t_\tSpaceAfter=No
        2.1\t_\t_\t_\t_\t_\t_\t_\t_\tEntity=(e1)
        2.2\t_\t_\t_\t_\t_\t_\t_\t_\tEntity=(e4
        2.3\t_\t_\t_\t_\t_\t_\t_\t_\tEntity=e4)
        3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_
        """;
    try (ConlluCorefDocumentStream stream = stream(conllu, ConlluTagset.X)) {
      final Document document = stream.read();
      Assertions.assertEquals("Ann saw the dog.\nIt barked.", document.text());
      final List<Annotation<CorefMention>> chains = document.get(CorefAnnotator.GOLD_CHAINS);
      Assertions.assertEquals(List.of(new Span(0, 3), new Span(8, 15), new Span(17, 19)),
          chains.stream().map(Annotation::span).toList());
      Assertions.assertEquals(List.of(0, 1, 1),
          chains.stream().map(a -> a.value().chain()).toList());
    }
  }

  @Test
  void testDiscontinuousMentionPartsJoinTheirEntity() throws IOException {
    final String parts = "1\tKim\tKim\tPROPN\tNNP\t_\t0\troot\t_\tEntity=(e5[1/2]-person-1)\n"
        + "2\tand\tand\tCCONJ\tCC\t_\t3\tcc\t_\t_\n"
        + "3\tLee\tLee\tPROPN\tNNP\t_\t1\tconj\t_\tEntity=(e5[2/2]-person-1)\n";
    try (ConlluCorefDocumentStream stream = stream(parts, ConlluTagset.X)) {
      final List<Annotation<CorefMention>> chains =
          stream.read().get(CorefAnnotator.GOLD_CHAINS);
      Assertions.assertEquals(2, chains.size());
      Assertions.assertEquals(chains.get(0).value().chain(), chains.get(1).value().chain());
    }
  }

  @Test
  void testNestedEntitiesAreNumberedByFirstMentionStart() throws IOException {
    final String nested = "1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\tEntity=(outer\n"
        + "2\tcompany\tcompany\tNOUN\tNN\t_\t3\tnsubj\t_\tEntity=(inner)\n"
        + "3\tgrew\tgrow\tVERB\tVBD\t_\t0\troot\t_\tEntity=outer)\n";
    try (ConlluCorefDocumentStream stream = stream(nested, ConlluTagset.X)) {
      final List<Annotation<CorefMention>> chains =
          stream.read().get(CorefAnnotator.GOLD_CHAINS);
      Assertions.assertEquals(new Span(0, 16), chains.get(0).span());
      Assertions.assertEquals(0, chains.get(0).value().chain());
      Assertions.assertEquals(new Span(4, 11), chains.get(1).span());
      Assertions.assertEquals(1, chains.get(1).value().chain());
    }
  }

  /**
   * The chain numbers follow the first mention of each entity in span order, longest
   * first at the same start, even when the source lists a shorter bracket before the
   * one that encloses it, so the layer reads like the chains layer of the annotator.
   */
  @Test
  void testChainsAreNumberedInSpanOrderNotBracketOrder() throws IOException {
    final String nested = "1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\tEntity=(inner)(outer\n"
        + "2\tcompany\tcompany\tNOUN\tNN\t_\t3\tnsubj\t_\tEntity=outer)\n"
        + "3\tgrew\tgrow\tVERB\tVBD\t_\t0\troot\t_\tEntity=(inner)\n";
    try (ConlluCorefDocumentStream stream = stream(nested, ConlluTagset.X)) {
      final List<Annotation<CorefMention>> chains =
          stream.read().get(CorefAnnotator.GOLD_CHAINS);
      Assertions.assertEquals(List.of(new Span(0, 11), new Span(0, 3), new Span(12, 16)),
          chains.stream().map(Annotation::span).toList());
      Assertions.assertEquals(List.of(0, 1, 1),
          chains.stream().map(a -> a.value().chain()).toList());
    }
  }

  @Test
  void testSkipsDocumentBlockWithoutTokens() throws IOException {
    final String withEmptyBlock = "# newdoc id = metadata-only\n"
        + "# text = no token rows follow\n"
        + "# newdoc id = actual\n"
        + "1\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\tEntity=(3)\n";
    try (ConlluCorefDocumentStream stream = stream(withEmptyBlock, ConlluTagset.X)) {
      Assertions.assertEquals("Acme", stream.read().text());
      Assertions.assertNull(stream.read());
    }
  }

  /** A word row of one entity bracket value. */
  private static String row(String id, String entity) {
    return id + "\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\tEntity=" + entity + "\n";
  }

  static Stream<Arguments> malformedDocuments() {
    final String shortRow = "1\tAcme";
    final String longRow = "1\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\t_\textra";
    final String blankForm = "1\t\t_\tPROPN\tNNP\t_\t0\troot\t_\t_";
    final String blankTag = "1\tAcme\t_\tPROPN\t\t_\t0\troot\t_\t_";
    return Stream.of(
        Arguments.of(row("1", "(3"), "line 1: entity 3 is never closed"),
        Arguments.of(row("1", "3)"), "line 1: entity 3 is closed but not open"),
        Arguments.of(row("1", "(3") + row("2", "3"), "line 2: entity close is missing ')': 3"),
        Arguments.of(row("1", "(3") + "\n" + row("1", "3)"),
            "line 2: entity 3 crosses a sentence boundary"),
        Arguments.of(row("1", "(4(3") + row("2", "3)"), "line 2: entity 4 is never closed"),
        Arguments.of(row("1", "()"), "line 1: entity id must not be empty"),
        Arguments.of(row("1", ""), "line 1: entity id must not be empty"),
        Arguments.of(row("1", "(-person)"), "line 1: entity id must not be empty"),
        Arguments.of(shortRow + "\n", "line 1: expected 10 columns: " + shortRow),
        Arguments.of(longRow + "\n", "line 1: expected 10 columns: " + longRow),
        Arguments.of(blankForm + "\n", "line 1: column 2 must not be blank: " + blankForm),
        Arguments.of(blankTag + "\n", "line 1: column 5 must not be blank: " + blankTag),
        Arguments.of("# speaker =   \n" + row("1", "(3)"),
            "line 1: speaker label must not be blank"),
        Arguments.of(row("2", "(3)"), "line 1: expected token id 1 but found 2"),
        Arguments.of(row("1", "(3)") + row("1", "(3)"),
            "line 2: expected token id 2 but found 1"),
        Arguments.of(row("1", "(3)") + row("3", "(3)"),
            "line 2: expected token id 2 but found 3"));
  }

  /**
   * Malformed input fails with the number of the line at fault, counted from the start
   * of the input; a mention left open is reported at the line that ends its sentence or
   * document.
   */
  @ParameterizedTest
  @MethodSource("malformedDocuments")
  void testRejectsMalformedInputWithItsLineNumber(String conllu, String message)
      throws IOException {
    try (ConlluCorefDocumentStream stream = stream(conllu, ConlluTagset.X)) {
      final InvalidFormatException e =
          Assertions.assertThrows(InvalidFormatException.class, stream::read);
      Assertions.assertEquals(message, e.getMessage());
    }
  }

  /** Line numbers count every line of the input, across documents. */
  @Test
  void testLineNumbersContinueAcrossDocuments() throws IOException {
    final String conllu = "# newdoc id = first\n" + row("1", "(3)") + "\n"
        + "# newdoc id = second\n" + row("1", "(3)") + row("2", "3)");
    try (ConlluCorefDocumentStream stream = stream(conllu, ConlluTagset.X)) {
      Assertions.assertEquals("Acme", stream.read().text());
      final InvalidFormatException e =
          Assertions.assertThrows(InvalidFormatException.class, stream::read);
      Assertions.assertEquals("line 6: entity 3 is closed but not open", e.getMessage());
      stream.reset();
      Assertions.assertEquals("Acme", stream.read().text());
    }
  }

  /**
   * A column made of Unicode whitespace only is blank whatever {@link WhitespaceMode} the
   * process runs in; U+0085 has the White_Space property but is neither a JDK whitespace nor a
   * space separator, so it only fails under the legacy mode when the check is mode-independent.
   */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028", "\u0085"})
  void testRejectsUnicodeBlankColumnsInEveryWhitespaceMode(String blank) throws IOException {
    WhitespaceMode.setActive(WhitespaceMode.LEGACY);
    final String row = "1\t" + blank + "\t_\tPROPN\tNNP\t_\t0\troot\t_\t_";
    try (ConlluCorefDocumentStream blankForm = stream(row + "\n", ConlluTagset.X)) {
      final InvalidFormatException e =
          Assertions.assertThrows(InvalidFormatException.class, blankForm::read);
      Assertions.assertEquals("line 1: column 2 must not be blank: " + row, e.getMessage());
    } finally {
      WhitespaceMode.reset();
    }
  }

  @Test
  void testTrimsUnicodeWhitespaceAroundSpeakerLabels() throws IOException {
    try (ConlluCorefDocumentStream stream = stream(
        "# speaker = \u00A0Ann\u3000\n1\tAcme\t_\tPROPN\tNNP\t_\t0\troot\t_\t_\n",
        ConlluTagset.X)) {
      Assertions.assertEquals(List.of(new Annotation<>(new Span(0, 4), "Ann")),
          stream.read().get(CorefAnnotator.SPEAKERS));
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {
      "word", "0", "01", "1.0", "01.1", "1.01", "1.1.1",
      "1-1", "2-1", "0-1", "1-0", "1--2"
  })
  void testRejectsMalformedWordIds(String id) throws IOException {
    try (ConlluCorefDocumentStream stream = stream(
        id + "\tAcme\tAcme\tPROPN\tNNP\t_\t0\troot\t_\t_\n", ConlluTagset.X)) {
      final InvalidFormatException e =
          Assertions.assertThrows(InvalidFormatException.class, stream::read);
      Assertions.assertEquals("line 1: invalid token id: " + id, e.getMessage());
    }
  }

  @Test
  void testRejectsNullArguments() {
    Assertions.assertEquals("in must not be null",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new ConlluCorefDocumentStream(null, ConlluTagset.X)).getMessage());
    Assertions.assertEquals("tagset must not be null",
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> new ConlluCorefDocumentStream(
                () -> new ByteArrayInputStream(new byte[0]), null)).getMessage());
  }
}
