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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.util.Span;

/** Tests joining touching tokens that spell a symbol sequence. */
class SymbolSequenceTokenizerTest {

  /** Splits every character into its own token, except runs of ASCII letters and digits. */
  private static final Tokenizer CHARACTERS = new Tokenizer() {
    @Override
    public String[] tokenize(String s) {
      return Span.spansToStrings(tokenizePos(s), s);
    }

    @Override
    public Span[] tokenizePos(String s) {
      final List<Span> spans = new ArrayList<>();
      int i = 0;
      while (i < s.length()) {
        final char c = s.charAt(i);
        if (c == ' ') {
          i++;
          continue;
        }
        int end = i + 1;
        if (Character.isLetterOrDigit(c)) {
          while (end < s.length() && Character.isLetterOrDigit(s.charAt(end))) {
            end++;
          }
        }
        spans.add(new Span(i, end));
        i = end;
      }
      return spans.toArray(new Span[0]);
    }
  };

  private static final SymbolSequenceTokenizer JOINER = new SymbolSequenceTokenizer(CHARACTERS);

  @ParameterizedTest
  @ValueSource(strings = {"C++", "C#", ".NET", "R&D", "r&d", "->", "<<=", "===", "UTF-8",
      "I/O", "Node.js", "a/k/a", "w/o", "||", "..."})
  void testListedSequencesBecomeOneToken(String sequence) {
    Assertions.assertArrayEquals(new String[] {"use", sequence, "now"},
        JOINER.tokenize("use " + sequence + " now"));
  }

  @Test
  void testLongestListedMatchWins() {
    Assertions.assertArrayEquals(new String[] {"<<", "x", "<<=", "y", "<", "z"},
        JOINER.tokenize("<<x <<=y <z"));
  }

  @Test
  void testAPrefixWithoutAListedSequenceStaysSplit() {
    Assertions.assertArrayEquals(new String[] {"UTF", "-", "x", "R", "&", "d"},
        JOINER.tokenize("UTF-x R&d"));
  }

  @Test
  void testTokensWithAGapAreNotJoined() {
    final String text = "C+ +";

    Assertions.assertArrayEquals(new Span[] {new Span(0, 1), new Span(1, 2), new Span(3, 4)},
        JOINER.tokenizePos(text));
  }

  @Test
  void testSpansKeepTheirOffsets() {
    Assertions.assertArrayEquals(new Span[] {new Span(0, 3), new Span(4, 9), new Span(10, 14)},
        JOINER.tokenizePos("C++ rocks .NET"));
  }

  @Test
  void testCustomSequences() {
    final SymbolSequenceTokenizer custom =
        new SymbolSequenceTokenizer(CHARACTERS, List.of("foo+bar", "+-"));

    Assertions.assertArrayEquals(new String[] {"foo+bar", "C", "+", "+", "+-"},
        custom.tokenize("foo+bar C++ +-"));
    Assertions.assertEquals(List.of("+-", "foo+bar"), custom.sequences());
  }

  @Test
  void testWithoutSequencesNothingJoins() {
    final SymbolSequenceTokenizer none = new SymbolSequenceTokenizer(CHARACTERS, List.of());

    Assertions.assertArrayEquals(CHARACTERS.tokenize("C++ R&D"), none.tokenize("C++ R&D"));
  }

  @Test
  void testJoinsTheOutputOfAnOpenNlpTokenizer() {
    final SymbolSequenceTokenizer simple = new SymbolSequenceTokenizer(SimpleTokenizer.INSTANCE);

    Assertions.assertArrayEquals(new String[] {"C++", "and", "C#", "on", ".NET", "->", "R&D"},
        simple.tokenize("C++ and C# on .NET -> R&D"));
  }

  @Test
  void testJoinAcceptsSpansFromAnySource() {
    final Span[] tokens = {new Span(0, 1, "word"), new Span(1, 2), new Span(2, 3), new Span(4, 6)};

    final Span[] joined = JOINER.join("C++ go", tokens);

    Assertions.assertArrayEquals(new Span[] {new Span(0, 3), new Span(4, 6)}, joined);
    Assertions.assertSame(tokens[3], joined[1]);
    Assertions.assertArrayEquals(new Span[0], JOINER.join("", new Span[0]));
  }

  @Test
  void testJoinComparesTokensWithoutCopyingTheText() {
    final String value = "use C++ and .NET now";
    final int[] copies = new int[1];
    final CharSequence text = new CharSequence() {
      @Override
      public int length() {
        return value.length();
      }

      @Override
      public char charAt(int index) {
        return value.charAt(index);
      }

      @Override
      public CharSequence subSequence(int start, int end) {
        copies[0]++;
        return value.subSequence(start, end);
      }

      @Override
      public String toString() {
        copies[0]++;
        return value;
      }
    };

    final Span[] joined = JOINER.join(text, CHARACTERS.tokenizePos(value));

    Assertions.assertArrayEquals(new String[] {"use", "C++", "and", ".NET", "now"},
        Span.spansToStrings(joined, value));
    Assertions.assertEquals(0, copies[0]);
  }

  @Test
  void testJoinedSpanKeepsTheTypeAllTokensShare() {
    final Span[] typed = {new Span(0, 1, "sym"), new Span(1, 2, "sym"), new Span(2, 3, "sym")};
    final Span[] mixed = {new Span(0, 1, "word"), new Span(1, 2, "sym"), new Span(2, 3, "sym")};
    final Span[] partly = {new Span(0, 1), new Span(1, 2, "sym"), new Span(2, 3, "sym")};

    Assertions.assertArrayEquals(new Span[] {new Span(0, 3, "sym")}, JOINER.join("C++", typed));
    Assertions.assertArrayEquals(new Span[] {new Span(0, 3)}, JOINER.join("C++", mixed));
    Assertions.assertArrayEquals(new Span[] {new Span(0, 3)}, JOINER.join("C++", partly));
  }

  @Test
  void testDefaultSequencesAreSortedAndUnmodifiable() {
    final List<String> sorted = new ArrayList<>(SymbolSequenceTokenizer.DEFAULT_SEQUENCES);
    sorted.sort(null);

    Assertions.assertEquals(sorted, SymbolSequenceTokenizer.DEFAULT_SEQUENCES);
    Assertions.assertEquals(SymbolSequenceTokenizer.DEFAULT_SEQUENCES, JOINER.sequences());
    Assertions.assertThrows(UnsupportedOperationException.class,
        () -> SymbolSequenceTokenizer.DEFAULT_SEQUENCES.add("x"));
  }

  @Test
  void testRejectsInvalidArguments() {
    Assertions.assertThrows(IllegalArgumentException.class, () -> new SymbolSequenceTokenizer(null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new SymbolSequenceTokenizer(CHARACTERS, null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new SymbolSequenceTokenizer(CHARACTERS, Arrays.asList("C++", null)));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new SymbolSequenceTokenizer(CHARACTERS, List.of("")));
    Assertions.assertThrows(IllegalArgumentException.class, () -> JOINER.join(null, new Span[0]));
    Assertions.assertThrows(IllegalArgumentException.class, () -> JOINER.join("ab", null));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> JOINER.join("ab", new Span[] {null}));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> JOINER.join("ab", new Span[] {new Span(0, 3)}));
  }

  @Test
  void testRejectsNullText() {
    final SymbolSequenceTokenizer simple = new SymbolSequenceTokenizer(SimpleTokenizer.INSTANCE);

    Assertions.assertEquals("text must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> simple.tokenizePos(null)).getMessage());
    Assertions.assertEquals("text must not be null", Assertions.assertThrows(
        IllegalArgumentException.class, () -> simple.tokenize(null)).getMessage());
  }
}
