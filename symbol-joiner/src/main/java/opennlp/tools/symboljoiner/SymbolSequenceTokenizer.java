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
import java.util.Collection;
import java.util.List;
import java.util.Objects;
import java.util.TreeSet;

import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * Joins touching tokens that spell a symbol sequence, such as {@code C++}, {@code .NET},
 * {@code ->} or {@code R&D}, into one token.
 *
 * <p>Many tokenizers split these sequences at each symbol. This tokenizer runs a delegate
 * and, from left to right, joins the longest run of touching tokens whose text is in its
 * table. A token is touching the one before it when it starts where that token ends. A
 * run is extended only while its text is a prefix of a listed sequence, so {@code x-->0}
 * gives {@code --} and {@code >}, as a lexer would. Matching compares UTF-16 code units and
 * is case-sensitive, so the table lists the case forms it accepts. The delegate must return
 * the symbols as tokens: {@link opennlp.tools.tokenize.uax29.WordTokenizer} removes them,
 * so no symbol is left to join. {@link #join(CharSequence, Span[])} applies the same rule to
 * spans from any source. A joined span has the type that all of its tokens share, or no
 * type when their types differ; other spans are returned as given.</p>
 *
 * <p>An instance is safe for concurrent use when its delegate is.</p>
 *
 * @since 3.0.0
 */
public final class SymbolSequenceTokenizer implements Tokenizer {

  /**
   * The default table: operators of common programming languages, the names of
   * programming languages and frameworks spelled with symbols, abbreviations written with
   * a slash or an ampersand, and the UTF encoding names. Sorted and unmodifiable.
   */
  public static final List<String> DEFAULT_SEQUENCES = List.of(
      "!=", "!==", "%=", "&&", "&=", "**", "*=", "++", "+=", "--", "-=", "->", "..", "...", "..=",
      ".NET", ".net", "//", "/=", "::", ":=", "<-", "<->", "<<", "<<=", "<=", "<=>", "<>", "<|",
      "<~", "==", "===", "=>", ">=", ">>", ">>=", ">>>", "A&E", "ASP.NET", "AT&T", "B&B", "C#",
      "C++", "C/O", "D3.js", "F#", "I/O", "M&A", "N/A", "Next.js", "Node.js", "Nuxt.js",
      "Objective-C", "P&L", "Q#", "Q&A", "R&D", "React.js", "S&L", "S&P", "Three.js", "UTF-16",
      "UTF-32", "UTF-8", "VB.NET", "Vue.js", "W/O", "^=", "a/k/a", "asp.net", "c#", "c++", "c/o",
      "d/b/a", "d3.js", "f#", "i/o", "n/a", "next.js", "node.js", "nuxt.js", "objective-c", "q#",
      "r&d", "react.js", "three.js", "utf-16", "utf-32", "utf-8", "vb.net", "vue.js", "w/", "w/o",
      "|=", "|>", "||", "~>");

  private final Tokenizer delegate;
  private final String[] sequences;
  private final int longest;

  /**
   * Initializes a tokenizer with the {@link #DEFAULT_SEQUENCES}.
   *
   * @param delegate The tokenizer whose tokens are joined. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code delegate} is {@code null}.
   */
  public SymbolSequenceTokenizer(Tokenizer delegate) {
    this(delegate, DEFAULT_SEQUENCES);
  }

  /**
   * Initializes a tokenizer with a table of sequences.
   *
   * @param delegate The tokenizer whose tokens are joined. Must not be {@code null}.
   * @param sequences The sequences to join. Must not be {@code null} or contain
   *                  {@code null} or an empty string. It may be empty, which joins
   *                  nothing. The collection is copied and duplicates are removed.
   * @throws IllegalArgumentException Thrown if an argument is invalid.
   */
  public SymbolSequenceTokenizer(Tokenizer delegate, Collection<String> sequences) {
    this.delegate = ParamChecks.requireNonNullArg(delegate, "delegate");
    ParamChecks.requireNonNullArg(sequences, "sequences");
    final TreeSet<String> sorted = new TreeSet<>();
    for (final String sequence : sequences) {
      if (sequence == null || sequence.isEmpty()) {
        throw new IllegalArgumentException("sequences must not contain null or an empty string");
      }
      sorted.add(sequence);
    }
    this.sequences = sorted.toArray(new String[0]);
    int max = 0;
    for (final String sequence : this.sequences) {
      max = Math.max(max, sequence.length());
    }
    longest = max;
  }

  /** {@return the table of sequences in the order of {@link String#compareTo(String)}, unmodifiable} */
  public List<String> sequences() {
    return List.of(sequences);
  }

  /**
   * {@inheritDoc}
   *
   * @param text The text to tokenize. Must not be {@code null}.
   * @return The tokens, with the listed sequences joined.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}, or if the
   *     delegate returns spans that {@link #join(CharSequence, Span[])} rejects.
   */
  @Override
  public String[] tokenize(String text) {
    return Span.spansToStrings(tokenizePos(text), text);
  }

  /**
   * {@inheritDoc}
   *
   * @param text The text to tokenize. Must not be {@code null}.
   * @return The spans of the tokens in {@code text}, with the listed sequences joined.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}, or if the
   *     delegate returns spans that {@link #join(CharSequence, Span[])} rejects.
   */
  @Override
  public Span[] tokenizePos(String text) {
    ParamChecks.requireNonNullArg(text, "text");
    return join(text, delegate.tokenizePos(text));
  }

  /**
   * Joins touching tokens whose text is a listed sequence. A token is joined only to the
   * token before it in the array, and only when it starts where that token ends, so spans
   * that are out of order, overlap or have a gap between them are returned as given, in the
   * given order. An empty span inside a run of touching tokens becomes part of the run.
   *
   * @param text The text the tokens cover. Must not be {@code null}.
   * @param tokens The tokens, normally in text order. Must not be {@code null}, contain
   *               {@code null}, or reach past the text. The array is not modified.
   * @return The tokens with the listed sequences joined. Unjoined spans are the given
   *         objects. A joined span has the type that all of its tokens share, or no type
   *         when their types differ.
   * @throws IllegalArgumentException Thrown if an argument is invalid.
   */
  public Span[] join(CharSequence text, Span[] tokens) {
    ParamChecks.requireNonNullArg(text, "text");
    ParamChecks.requireNonNullArg(tokens, "tokens");
    for (final Span token : tokens) {
      if (token == null) {
        throw new IllegalArgumentException("tokens must not contain null");
      }
      if (token.getEnd() > text.length()) {
        throw new IllegalArgumentException("tokens must lie within the text: " + token);
      }
    }
    final List<Span> joined = new ArrayList<>(tokens.length);
    int i = 0;
    while (i < tokens.length) {
      final int last = longestMatch(text, tokens, i);
      joined.add(last == i ? tokens[i] : joinedSpan(tokens, i, last));
      i = last + 1;
    }
    return joined.toArray(new Span[0]);
  }

  /**
   * Creates the span of joined tokens.
   *
   * @param tokens The tokens.
   * @param first The index of the first joined token.
   * @param last The index of the last joined token.
   * @return The span from the first to the last token, with the type that all of them
   *     share, or without a type when their types differ.
   */
  private Span joinedSpan(Span[] tokens, int first, int last) {
    final String type = tokens[first].getType();
    for (int k = first + 1; k <= last; k++) {
      if (!Objects.equals(type, tokens[k].getType())) {
        return new Span(tokens[first].getStart(), tokens[last].getEnd());
      }
    }
    return new Span(tokens[first].getStart(), tokens[last].getEnd(), type);
  }

  /**
   * Finds the last token of the longest listed sequence that starts with a token.
   *
   * @param text The text.
   * @param tokens The tokens.
   * @param first The index of the first token.
   * @return The index of the last token of the match, or {@code first} when none matches.
   */
  private int longestMatch(CharSequence text, Span[] tokens, int first) {
    final int start = tokens[first].getStart();
    int best = first;
    int entry = 0;
    for (int j = first; j < tokens.length; j++) {
      if (j > first && tokens[j].getStart() != tokens[j - 1].getEnd()) {
        break;
      }
      final int end = tokens[j].getEnd();
      if (end - start > longest) {
        break;
      }
      // The candidate only grows, so its first entry is not before the previous one.
      entry = lowerBound(text, start, end, entry);
      if (entry == sequences.length || !startsWith(sequences[entry], text, start, end)) {
        break;
      }
      if (j > first && sequences[entry].length() == end - start) {
        best = j;
      }
    }
    return best;
  }

  /**
   * Finds the first table entry that is not less than a candidate. The entries that start
   * with the candidate follow it directly.
   *
   * @param text The text.
   * @param start The start of the candidate in the text.
   * @param end The end of the candidate in the text.
   * @param from The index to search from. No entry before it may be greater than or equal
   *     to the candidate.
   * @return The index of that entry, or the table length.
   */
  private int lowerBound(CharSequence text, int start, int end, int from) {
    int low = from;
    int high = sequences.length;
    while (low < high) {
      final int middle = (low + high) >>> 1;
      if (compare(sequences[middle], text, start, end) < 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  /**
   * Compares a table entry with a candidate in the order of {@link String#compareTo(String)}.
   *
   * @param entry The table entry.
   * @param text The text.
   * @param start The start of the candidate in the text.
   * @param end The end of the candidate in the text.
   * @return A negative number, zero or a positive number when the entry is less than, equal
   *     to or greater than the candidate.
   */
  private int compare(String entry, CharSequence text, int start, int end) {
    final int length = end - start;
    final int common = Math.min(entry.length(), length);
    for (int k = 0; k < common; k++) {
      final int difference = entry.charAt(k) - text.charAt(start + k);
      if (difference != 0) {
        return difference;
      }
    }
    return entry.length() - length;
  }

  /**
   * Tests whether a table entry starts with a candidate.
   *
   * @param entry The table entry.
   * @param text The text.
   * @param start The start of the candidate in the text.
   * @param end The end of the candidate in the text.
   * @return {@code true} when the entry starts with the candidate.
   */
  private boolean startsWith(String entry, CharSequence text, int start, int end) {
    final int length = end - start;
    if (entry.length() < length) {
      return false;
    }
    for (int k = 0; k < length; k++) {
      if (entry.charAt(k) != text.charAt(start + k)) {
        return false;
      }
    }
    return true;
  }
}
