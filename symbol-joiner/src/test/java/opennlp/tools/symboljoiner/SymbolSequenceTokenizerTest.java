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
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.tokenize.uax29.WordTokenizer;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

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
  void testJoinsOperatorsAndNamesInOneSentence() {
    final SymbolSequenceTokenizer simple = new SymbolSequenceTokenizer(SimpleTokenizer.INSTANCE);

    Assertions.assertArrayEquals(new String[] {"Migrating", "C++", "&", ".NET", "->", "C#", "in",
        "R&D", "+", "Node.js", "(", "x", "+=", "1", "&&", "a", "==", "b", ")"},
        simple.tokenize("Migrating C++ & .NET -> C# in R&D + Node.js (x += 1 && a == b)"));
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

  /** {@return the default sequences} */
  static Stream<String> defaultSequences() {
    return SymbolSequenceTokenizer.DEFAULT_SEQUENCES.stream();
  }

  @ParameterizedTest
  @MethodSource("defaultSequences")
  void testEveryDefaultSequenceJoins(String sequence) {
    final String text = "use " + sequence + " now";
    final SymbolSequenceTokenizer simple = new SymbolSequenceTokenizer(SimpleTokenizer.INSTANCE);

    Assertions.assertArrayEquals(new String[] {"use", sequence, "now"}, JOINER.tokenize(text));
    Assertions.assertArrayEquals(new String[] {"use", sequence, "now"}, simple.tokenize(text));
  }

  @Test
  void testDefaultSequencesContainASymbolAndNoWhitespace() {
    for (final String sequence : SymbolSequenceTokenizer.DEFAULT_SEQUENCES) {
      Assertions.assertTrue(sequence.length() >= 2, sequence);
      Assertions.assertTrue(sequence.codePoints().anyMatch(c -> !Character.isLetterOrDigit(c)),
          sequence);
      Assertions.assertTrue(sequence.codePoints().noneMatch(StringUtil::isUnicodeWhitespace),
          sequence);
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"R&d", "r&D", "Q&a", ".Net", "Utf-8", "N/a", "Node.JS"})
  void testMatchingIsCaseSensitive(String text) {
    Assertions.assertArrayEquals(CHARACTERS.tokenize(text), JOINER.tokenize(text));
  }

  @Test
  void testTheLongestSequenceFromTheLeftWins() {
    Assertions.assertArrayEquals(new String[] {"x", "--", ">", "0"}, JOINER.tokenize("x-->0"));
    Assertions.assertArrayEquals(new String[] {"===", "=>"}, JOINER.tokenize("====>"));
    Assertions.assertArrayEquals(new String[] {"<->", ">"}, JOINER.tokenize("<->>"));
    Assertions.assertArrayEquals(new String[] {"...", "="}, JOINER.tokenize("...="));
    final SymbolSequenceTokenizer custom =
        new SymbolSequenceTokenizer(CHARACTERS, List.of("a+", "+b"));
    Assertions.assertArrayEquals(new String[] {"a+", "b"}, custom.tokenize("a+b"));
  }

  @Test
  void testTokensWithAnInvisibleGapAreNotJoined() {
    final Span[] tokens = {new Span(0, 1), new Span(2, 3), new Span(3, 4)};

    Assertions.assertArrayEquals(new Span[] {new Span(0, 1), new Span(2, 4)},
        JOINER.join("C\u200B++", tokens));
  }

  @Test
  void testSpansOutOfOrderOrOverlappingAreKept() {
    final Span[] unordered = {new Span(4, 5), new Span(0, 1), new Span(1, 2), new Span(2, 3)};
    final Span[] backwards = {new Span(2, 3), new Span(1, 2), new Span(0, 1)};
    final Span[] overlapping = {new Span(0, 2), new Span(1, 3)};
    final Span[] repeated = {new Span(0, 1), new Span(1, 2), new Span(1, 2), new Span(2, 3)};
    final Span[] withEmpty = {new Span(0, 1), new Span(1, 1), new Span(1, 2), new Span(2, 3)};

    Assertions.assertArrayEquals(new Span[] {new Span(4, 5), new Span(0, 3)},
        JOINER.join("C++ x", unordered));
    Assertions.assertArrayEquals(backwards, JOINER.join("C++", backwards));
    final Span[] kept = JOINER.join("C++", overlapping);
    Assertions.assertSame(overlapping[0], kept[0]);
    Assertions.assertSame(overlapping[1], kept[1]);
    Assertions.assertArrayEquals(new Span[] {new Span(0, 1), new Span(1, 2), new Span(1, 3)},
        JOINER.join("C++", repeated));
    Assertions.assertArrayEquals(new Span[] {new Span(0, 3)}, JOINER.join("C++", withEmpty));
  }

  @Test
  void testJoinLeavesTheInputArrayAlone() {
    final Span[] tokens = CHARACTERS.tokenizePos("C++ R&D");
    final Span[] copy = tokens.clone();

    JOINER.join("C++ R&D", tokens);

    Assertions.assertArrayEquals(copy, tokens);
  }

  @Test
  void testJoinAgreesWithAnExhaustiveSearch() {
    final List<String> table = List.of("+", "++", "+=", "C++", "C#", "<<", "<<=", "a+", "+b",
        "a+b+c", "..", "...");
    final Set<String> members = new HashSet<>(table);
    final SymbolSequenceTokenizer joiner = new SymbolSequenceTokenizer(CHARACTERS, table);
    final String alphabet = "+++<<==...aabbcC#";
    final Random random = new Random(20261207L);
    for (int round = 0; round < 5000; round++) {
      final StringBuilder text = new StringBuilder();
      final int length = random.nextInt(16);
      for (int k = 0; k < length; k++) {
        text.append(alphabet.charAt(random.nextInt(alphabet.length())));
      }
      final List<Span> spans = new ArrayList<>();
      int at = 0;
      while (at < length) {
        if (random.nextInt(8) == 0) {
          at++;
          continue;
        }
        final int end = Math.min(length, at + (random.nextInt(4) == 0 ? 2 : 1));
        spans.add(new Span(at, end));
        at = end;
      }
      final Span[] tokens = spans.toArray(new Span[0]);

      Assertions.assertArrayEquals(exhaustiveJoin(text.toString(), tokens, members),
          joiner.join(text, tokens), text::toString);
    }
  }

  /**
   * Joins tokens by trying each run of touching tokens against a set, without the prefix
   * search of the tokenizer.
   *
   * @param text The text.
   * @param tokens The tokens.
   * @param members The sequences.
   * @return The joined tokens.
   */
  private static Span[] exhaustiveJoin(String text, Span[] tokens, Set<String> members) {
    final List<Span> joined = new ArrayList<>();
    int i = 0;
    while (i < tokens.length) {
      int best = i;
      for (int j = i + 1; j < tokens.length && tokens[j].getStart() == tokens[j - 1].getEnd();
           j++) {
        if (members.contains(text.substring(tokens[i].getStart(), tokens[j].getEnd()))) {
          best = j;
        }
      }
      joined.add(best == i ? tokens[i] : new Span(tokens[i].getStart(), tokens[best].getEnd()));
      i = best + 1;
    }
    return joined.toArray(new Span[0]);
  }

  @Test
  void testLongRunsOfTouchingTokens() {
    final Span[] tokens = new Span[4000];
    for (int k = 0; k < tokens.length; k++) {
      tokens[k] = new Span(k, k + 1);
    }

    Assertions.assertEquals(4000, JOINER.join("?".repeat(4000), tokens).length);
    final Span[] dots = JOINER.join(".".repeat(4000), tokens);
    Assertions.assertEquals(1334, dots.length);
    Assertions.assertEquals(new Span(0, 3), dots[0]);
    Assertions.assertEquals(new Span(3999, 4000), dots[1333]);
  }

  @Test
  void testDelegateMustKeepTheSymbols() {
    final SymbolSequenceTokenizer words = new SymbolSequenceTokenizer(new WordTokenizer());

    Assertions.assertArrayEquals(new String[] {"C", "and", "R", "D"}, words.tokenize("C++ and R&D"));
  }

  @Test
  void testRejectsInvalidDelegateResults() {
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new SymbolSequenceTokenizer(returning(null)).tokenizePos("abc"));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new SymbolSequenceTokenizer(returning(new Span[] {null})).tokenizePos("abc"));
    Assertions.assertThrows(IllegalArgumentException.class,
        () -> new SymbolSequenceTokenizer(returning(new Span[] {new Span(0, 4)})).tokenize("abc"));
  }

  /**
   * Creates a tokenizer that returns fixed spans.
   *
   * @param spans The spans to return.
   * @return The tokenizer.
   */
  private static Tokenizer returning(Span[] spans) {
    return new Tokenizer() {
      @Override
      public String[] tokenize(String s) {
        return Span.spansToStrings(spans, s);
      }

      @Override
      public Span[] tokenizePos(String s) {
        return spans;
      }
    };
  }

  @Test
  void testTheTableIsCopied() {
    final List<String> table = new ArrayList<>(List.of("x+", "x+"));
    final SymbolSequenceTokenizer custom = new SymbolSequenceTokenizer(CHARACTERS, table);
    table.add("y+");

    Assertions.assertEquals(List.of("x+"), custom.sequences());
    Assertions.assertThrows(UnsupportedOperationException.class, () -> custom.sequences().add("z"));
    Assertions.assertArrayEquals(new String[] {"x+", "y", "+"}, custom.tokenize("x+ y+"));
  }
}
