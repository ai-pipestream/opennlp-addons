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

package opennlp.tools.dehyphenation;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Document;
import opennlp.tools.termvector.TermVector;
import opennlp.tools.termvector.TermVectorAnnotator;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.TextNormalizer;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Runs the listings of the manual chapter {@code dehyphenation.xml}. The body of each method
 * is the listing of the section the method is named after, copied verbatim, so a change
 * here belongs in the chapter too.
 */
public class DehyphenationManualExampleTest {

  /** The listing of the section "Introduction". */
  @Test
  void testIntroduction() {
    DehyphenationCharSequenceNormalizer normalizer =
        DehyphenationCharSequenceNormalizer.getInstance();
    String text = "the litiga-\ntion ended";

    AlignedText aligned = normalizer.normalizeAligned(text);
    Span joined = aligned.toOriginalSpan(4, 14);

    assertEquals("the litigation ended", aligned.normalizedString());
    assertEquals("litiga-\ntion", joined.getCoveredText(text).toString());
  }

  /** The listing of the section "Hyphens and line breaks". */
  @Test
  void testHyphensAndLineBreaks() {
    DehyphenationCharSequenceNormalizer normalizer =
        DehyphenationCharSequenceNormalizer.getInstance();

    assertEquals("litigation", normalizer.normalize("litiga- \r\n   tion").toString());
    assertEquals("Gesellschaft", normalizer.normalize("Gesell\u2E17\nschaft").toString());
    assertEquals("well\u2011\nknown", normalizer.normalize("well\u2011\nknown").toString());
    assertEquals("litiga-\n\ftion", normalizer.normalize("litiga-\n\ftion").toString());
    assertEquals("litiga-\n", normalizer.normalize("litiga-\n").toString());
  }

  /** The listing of the section "Compounds and scripts without hyphenation". */
  @Test
  void testCompoundsAndScripts() {
    DehyphenationCharSequenceNormalizer normalizer =
        DehyphenationCharSequenceNormalizer.getInstance();

    assertEquals("Anglo-\nAmerican", normalizer.normalize("Anglo-\nAmerican").toString());
    assertEquals("LITIGATION", normalizer.normalize("LITIGA-\nTION").toString());
    assertEquals("McDonald", normalizer.normalize("Mc\u00AD\nDonald").toString());
    assertEquals("\u6771\u4EAC-\n\u5927\u962A",
        normalizer.normalize("\u6771\u4EAC-\n\u5927\u962A").toString());
    assertEquals("wellknown", normalizer.normalize("well-\nknown").toString());
  }

  /** The listing of the section "Using a lexicon". */
  @Test
  void testUsingALexicon() {
    Set<String> words = Set.of("well", "known", "litigation", "co-op", "mother-in-law");
    DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(words::contains);

    String text = "a well-\nknown litiga-\ntion at the co-\nop of my mother-\nin-\nlaw";
    String joined = normalizer.normalize(text).toString();

    assertEquals("a well-known litigation at the co-op of my mother-in-law", joined);
  }

  /** The listing of the section "Lexicon lookups". */
  @Test
  void testLexiconLookups() {
    List<String> asked = new ArrayList<>();
    DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(word -> {
          asked.add(word.toString());
          return word.toString().equals("application");
        });

    String joined = normalizer.normalize("l'appli-\ncation, 3rd-\nParty, well-known").toString();

    assertEquals("l'application, 3rd-Party, well-known", joined);
    assertEquals(List.of("application", "3rdParty", "3rdparty", "3rd", "3rd-Party",
        "3rd-party"), asked);
  }

  /** The listing of the section "Offsets". */
  @Test
  void testOffsets() {
    Set<String> words = Set.of("well", "known");
    DehyphenationCharSequenceNormalizer normalizer =
        new DehyphenationCharSequenceNormalizer(words::contains);
    String text = "a well-\n  known firm";

    AlignedText aligned = normalizer.normalizeAligned(text);

    assertEquals("a well-known firm", aligned.normalizedString());
    assertEquals(new Span(2, 15), aligned.toOriginalSpan(2, 12));
    assertEquals(new Span(10, 15), aligned.toOriginalSpan(7, 12));
    assertEquals(new Span(7, 7), aligned.toNormalizedSpan(7, 10));
  }

  /** The listing of the section "Normalization pipelines". */
  @Test
  void testNormalizationPipelines() {
    String text = "litiga-\ntion well\u2011\nknown";

    String first = TextNormalizer.builder()
        .with(DehyphenationCharSequenceNormalizer.getInstance())
        .whitespace()
        .build().normalize(text).toString();
    String last = TextNormalizer.builder()
        .whitespace()
        .with(DehyphenationCharSequenceNormalizer.getInstance())
        .build().normalize(text).toString();

    assertEquals("litigation well\u2011 known", first);
    assertEquals("litiga- tion well\u2011 known", last);
  }

  /** The listing of the section "Re-tokenizing term vectors". */
  @Test
  void testRetokenizingTermVectors() {
    OffsetAwareNormalizer pipeline = TextNormalizer.builder()
        .with(DehyphenationCharSequenceNormalizer.getInstance())
        .fullCaseFold()
        .buildAligned();
    Document document = Document.of("Word litiga-\ntion word");

    Document annotated = new RetokenizingTermVectorAnnotator(
        pipeline, WhitespaceTokenizer.INSTANCE).annotate(document);
    TermVector term = annotated.get(TermVectorAnnotator.TERM_VECTORS).get(1).value();
    String original = term.spans().get(0).getCoveredText(annotated.text()).toString();
    Document counted = new RetokenizingTermVectorAnnotator(pipeline,
        WhitespaceTokenizer.INSTANCE, TermVectorAnnotator.Mode.SCORING_ONLY).annotate(document);

    assertEquals("litigation", term.term());
    assertEquals(1, term.frequency());
    assertEquals("litiga-\ntion", original);
    assertEquals(TermVector.count("word", 2),
        counted.get(TermVectorAnnotator.TERM_VECTORS).get(0).value());
  }
}
