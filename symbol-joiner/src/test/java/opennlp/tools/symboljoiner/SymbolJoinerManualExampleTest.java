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

package opennlp.tools.symboljoiner;

import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.TextNormalizer;

/**
 * Runs the Java listings of the symbol joiner manual chapter. Each test method holds the code
 * of one listing, copied into the chapter without changes, and is named after its section.
 */
public class SymbolJoinerManualExampleTest {

  /** Maps a symbol, a fullwidth form and an emoji form to words, and leaves a currency sign. */
  @Test
  void testSymbolsAndWords() {
    final CharSequenceNormalizer symbols = SymbolJoinerCharSequenceNormalizer.getInstance();

    Assertions.assertEquals("and", symbols.normalize("&").toString());
    Assertions.assertEquals("and", symbols.normalize("\uFF06").toString());
    Assertions.assertEquals("copyright", symbols.normalize("\u00A9\uFE0F").toString());
    Assertions.assertEquals("\u20AC", symbols.normalize("\u20AC").toString());
  }

  /** Normalizes whitespace tokens and keeps their original spans. */
  @Test
  void testNormalizingSymbolTokens() {
    final String text = "Dungeons & Dragons";
    final CharSequenceNormalizer normalizer = TextNormalizer.builder()
        .with(SymbolJoinerCharSequenceNormalizer.getInstance())
        .caseFold()
        .build();
    final Span[] spans = WhitespaceTokenizer.INSTANCE.tokenizePos(text);
    final String[] forms = new String[spans.length];
    for (int i = 0; i < spans.length; i++) {
      forms[i] = normalizer.normalize(spans[i].getCoveredText(text)).toString();
    }

    Assertions.assertArrayEquals(new String[] {"dungeons", "and", "dragons"}, forms);
    Assertions.assertEquals(new Span(9, 10), spans[1]);
  }

  /** Replaces standalone symbols in an aligned pipeline and maps the words back. */
  @Test
  void testNormalizingSymbolsInRunningText() {
    final OffsetAwareNormalizer pipeline = TextNormalizer.builder()
        .with(StandaloneSymbolCharSequenceNormalizer.getInstance())
        .fullCaseFold()
        .buildAligned();

    final AlignedText aligned =
        pipeline.normalizeAligned("Dungeons & Dragons, R&D \u00A9\uFE0F 2026");

    Assertions.assertEquals("dungeons and dragons, r&d copyright 2026",
        aligned.normalizedString());
    Assertions.assertEquals(new Span(9, 10), aligned.toOriginalSpan(9, 12));
    Assertions.assertEquals(new Span(24, 26), aligned.toOriginalSpan(26, 35));
  }

  /** Joins split symbol sequences, the longest from the left. */
  @Test
  void testJoiningSymbolSequences() {
    final Tokenizer tokenizer = new SymbolSequenceTokenizer(SimpleTokenizer.INSTANCE);

    Assertions.assertArrayEquals(new String[] {"C++", "and", "C#", "on", ".NET", "->", "R&D"},
        tokenizer.tokenize("C++ and C# on .NET -> R&D"));
    Assertions.assertArrayEquals(new String[] {"x", "--", ">", "0"}, tokenizer.tokenize("x-->0"));
  }

  /** Joins typed spans from another source with a custom table. */
  @Test
  void testCustomSequencesAndSpans() {
    final SymbolSequenceTokenizer joiner =
        new SymbolSequenceTokenizer(SimpleTokenizer.INSTANCE, List.of("TCP/IP", "R&D"));
    final String text = "TCP/IP R&D";
    final Span[] tokens = {new Span(0, 3, "tok"), new Span(3, 4, "tok"), new Span(4, 6, "tok"),
        new Span(7, 8, "tok"), new Span(8, 9, "sym"), new Span(9, 10, "tok")};

    Assertions.assertEquals(List.of("R&D", "TCP/IP"), joiner.sequences());
    Assertions.assertArrayEquals(new Span[] {new Span(0, 6, "tok"), new Span(7, 10)},
        joiner.join(text, tokens));
  }
}
