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

package opennlp.tools.glossary;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.util.Span;

/**
 * An Aho-Corasick automaton over token values, shared by the matchers that compare
 * analyzed tokens rather than characters.
 *
 * <p>Each pattern is a sequence of token values. A scan reports every pattern that ends
 * at each token, and {@link #select(List, List)} keeps the hits by earliest start,
 * longest source span, greatest token count, then registration order.</p>
 *
 * <p>The automaton is built at construction and never changes, so a scan may run
 * concurrently with other scans.</p>
 *
 * @see <a href="https://doi.org/10.1145/360825.360855">Aho, Corasick (1975): Efficient
 *      string matching: An aid to bibliographic search</a>
 */
final class TokenPhraseAutomaton {

  /** The index of the automaton's root state, from which every scan starts. */
  private static final int ROOT = 0;

  /** The token count of each pattern, by registration index. */
  private final int[] patternLengths;

  /** The goto function: each state maps a token value to its target state. */
  private final List<Map<String, Integer>> transitions;

  /** The failure function: per state, the state to fall back to on a token miss. */
  private final int[] fail;

  /** Per state, the registration indexes of the patterns ending there. */
  private final int[][] outputs;

  /**
   * Builds the automaton.
   *
   * @param patterns The token value sequences, by registration index. Each must hold at
   *                 least one value. When two patterns are equal, the first one wins.
   */
  TokenPhraseAutomaton(List<List<String>> patterns) {
    this.patternLengths = new int[patterns.size()];
    this.transitions = new ArrayList<>();
    transitions.add(new HashMap<>());
    final List<List<Integer>> nodeOutputs = new ArrayList<>();
    nodeOutputs.add(new ArrayList<>());

    for (int pattern = 0; pattern < patterns.size(); pattern++) {
      final List<String> tokens = patterns.get(pattern);
      patternLengths[pattern] = tokens.size();
      int state = ROOT;
      for (final String token : tokens) {
        Integer next = transitions.get(state).get(token);
        if (next == null) {
          next = transitions.size();
          transitions.add(new HashMap<>());
          nodeOutputs.add(new ArrayList<>());
          transitions.get(state).put(token, next);
        }
        state = next;
      }
      nodeOutputs.get(state).add(pattern);
    }

    this.fail = new int[transitions.size()];
    final Deque<Integer> queue = new ArrayDeque<>();
    for (final int child : transitions.get(ROOT).values()) {
      fail[child] = ROOT;
      queue.add(child);
    }
    while (!queue.isEmpty()) {
      final int state = queue.remove();
      nodeOutputs.get(state).addAll(nodeOutputs.get(fail[state]));
      for (final Map.Entry<String, Integer> edge : transitions.get(state).entrySet()) {
        final int child = edge.getValue();
        fail[child] = step(fail[state], edge.getKey());
        queue.add(child);
      }
    }

    this.outputs = new int[transitions.size()][];
    for (int state = 0; state < transitions.size(); state++) {
      final List<Integer> ending = nodeOutputs.get(state);
      outputs[state] = new int[ending.size()];
      for (int i = 0; i < ending.size(); i++) {
        outputs[state][i] = ending.get(i);
      }
    }
  }

  /**
   * Finds every pattern occurrence in a token sequence and selects the non-overlapping
   * matches.
   *
   * @param values The token values in text order.
   * @param spans The source span of each token, aligned with {@code values}.
   * @param entries The glossary entries, by registration index.
   * @return The accepted matches in text order. Each covers the source text from its
   *         first token's start to its last token's end.
   */
  List<GlossaryMatch> match(List<String> values, List<Span> spans,
      List<GlossaryEntry> entries) {
    final List<int[]> hits = new ArrayList<>();
    int state = ROOT;
    for (int i = 0; i < values.size(); i++) {
      state = step(state, values.get(i));
      for (final int pattern : outputs[state]) {
        final int startToken = i - patternLengths[pattern] + 1;
        hits.add(new int[] {spans.get(startToken).getStart(), spans.get(i).getEnd(),
            pattern, patternLengths[pattern]});
      }
    }
    return select(hits, entries);
  }

  /**
   * Advances by one token value, following failure links on a miss.
   *
   * @param state The current state.
   * @param token The token value.
   * @return The next state.
   */
  private int step(int state, String token) {
    Integer next = transitions.get(state).get(token);
    while (next == null && state != ROOT) {
      state = fail[state];
      next = transitions.get(state).get(token);
    }
    return next == null ? ROOT : next;
  }

  /**
   * Selects matches by earliest start, longest source span, greatest token count,
   * then registration order.
   *
   * @param hits The raw hits as {@code {start, end, pattern, tokenLength}} tuples.
   * @param entries The glossary entries, by registration index.
   * @return The accepted matches in text order.
   */
  private static List<GlossaryMatch> select(List<int[]> hits, List<GlossaryEntry> entries) {
    hits.sort((a, b) -> {
      if (a[0] != b[0]) {
        return Integer.compare(a[0], b[0]);
      }
      if (a[1] != b[1]) {
        return Integer.compare(b[1], a[1]);
      }
      if (a[3] != b[3]) {
        return Integer.compare(b[3], a[3]);
      }
      return Integer.compare(a[2], b[2]);
    });
    return GlossaryMatchSelection.select(hits, entries);
  }
}
