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
package opennlp.subword.sentencepiece;

import java.io.Serializable;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Comparator;

/**
 * An immutable byte-level trie over vocabulary pieces, packed into flat arrays.
 *
 * <p>Encoding walks it one byte at a time ({@link #step(int, byte)}), so every piece that starts
 * at a given input position is enumerated in one forward pass. Wide nodes dispatch through a
 * 256-entry direct table and narrow nodes scan a short sorted label slice; both layouts enumerate
 * identical transitions.</p>
 */
final class PieceTrie implements Serializable {

  private static final long serialVersionUID = 30340094783102906L;

  /** The node id returned when no transition exists. */
  static final int DEAD = -1;

  // A node dispatches through a 256-entry slice of directPool when it has more children than
  // this; otherwise a linear scan of the sorted label slice is used.
  private static final int DIRECT_THRESHOLD = 8;

  /** The width of a wide node's direct dispatch slice. */
  private static final int DIRECT_TABLE_SIZE = 256;

  // Per node: the slice [childStart[n], childStart[n + 1]) of labels/childNodes, and the piece id
  // accepted at the node, or -1. Wide nodes additionally index directPool at directStart[n].
  private final int[] childStart;
  private final byte[] labels;
  private final int[] childNodes;
  private final int[] values;
  private final int[] directStart;
  private final int[] directPool;

  /**
   * Wraps the packed arrays produced by {@link #build(byte[][], int[])} and derives the
   * direct-dispatch tables for wide nodes.
   *
   * @param childStart Per node, the start of its edge slice; one trailing entry marks the end.
   * @param labels     The transition label of every edge.
   * @param childNodes The target node of every edge, parallel to {@code labels}.
   * @param values     Per node, the accepted piece id, or {@code -1}.
   */
  private PieceTrie(int[] childStart, byte[] labels, int[] childNodes, int[] values) {
    this.childStart = childStart;
    this.labels = labels;
    this.childNodes = childNodes;
    this.values = values;
    this.directStart = new int[values.length];
    int wide = 0;
    for (int node = 0; node < values.length; node++) {
      if (childStart[node + 1] - childStart[node] > DIRECT_THRESHOLD) {
        directStart[node] = wide * DIRECT_TABLE_SIZE;
        wide++;
      } else {
        directStart[node] = -1;
      }
    }
    this.directPool = new int[wide * DIRECT_TABLE_SIZE];
    Arrays.fill(directPool, DEAD);
    for (int node = 0; node < values.length; node++) {
      final int direct = directStart[node];
      if (direct >= 0) {
        for (int edge = childStart[node]; edge < childStart[node + 1]; edge++) {
          directPool[direct + (labels[edge] & 0xFF)] = childNodes[edge];
        }
      }
    }
  }

  /**
   * Builds a trie from pieces and their ids.
   *
   * <p>The keys are sorted by unsigned byte order, so the keys that share a prefix form one
   * range. The build walks these ranges breadth first: a node is a range of keys at a byte depth,
   * nodes are numbered in the order they are queued, and the edges of a node are written when it
   * is taken from the queue, so the edges of node {@code n} directly follow those of node
   * {@code n - 1}. The walk keeps no call stack, so a long piece needs no deep recursion.</p>
   *
   * @param pieces The UTF-8 bytes of each piece; must not be {@code null} or contain empty keys.
   * @param ids    The id stored for each piece, parallel to {@code pieces}.
   * @return The packed trie.
   * @throws IllegalArgumentException Thrown if a piece is defined more than once.
   */
  static PieceTrie build(byte[][] pieces, int[] ids) {
    final Integer[] order = new Integer[pieces.length];
    for (int i = 0; i < order.length; i++) {
      order[i] = i;
    }
    Arrays.sort(order, Comparator.comparing(i -> pieces[i], Arrays::compareUnsigned));

    // Per queued node: its range [rangeFrom, rangeTo) of sorted keys and its byte depth.
    final IntBuilder rangeFrom = new IntBuilder(pieces.length + 1);
    final IntBuilder rangeTo = new IntBuilder(pieces.length + 1);
    final IntBuilder depths = new IntBuilder(pieces.length + 1);
    final IntBuilder childStart = new IntBuilder(pieces.length + 2);
    final ByteBuilder labels = new ByteBuilder(pieces.length);
    final IntBuilder childNodes = new IntBuilder(pieces.length);
    final IntBuilder values = new IntBuilder(pieces.length + 1);
    rangeFrom.append(0);
    rangeTo.append(pieces.length);
    depths.append(0);
    for (int node = 0; node < rangeFrom.length(); node++) {
      final int to = rangeTo.get(node);
      final int depth = depths.get(node);
      int i = rangeFrom.get(node);
      int value = -1;
      // The sort puts the key that ends at this depth first; a second one is a duplicate.
      if (i < to && pieces[order[i]].length == depth) {
        if (i + 1 < to && pieces[order[i + 1]].length == depth) {
          throw duplicatePiece(new String(pieces[order[i]], StandardCharsets.UTF_8));
        }
        value = ids[order[i]];
        i++;
      }
      values.append(value);
      childStart.append(labels.length());
      while (i < to) {
        final byte label = pieces[order[i]][depth];
        int j = i + 1;
        while (j < to && pieces[order[j]][depth] == label) {
          j++;
        }
        labels.append(label);
        childNodes.append(rangeFrom.length());
        rangeFrom.append(i);
        rangeTo.append(j);
        depths.append(depth + 1);
        i = j;
      }
    }
    childStart.append(labels.length());
    return new PieceTrie(childStart.toArray(), labels.toArray(), childNodes.toArray(),
        values.toArray());
  }

  /** {@return the root node id} */
  int root() {
    return 0;
  }

  /**
   * Follows the transition labeled {@code b}.
   *
   * @param node The current node id.
   * @param b    The next key byte.
   * @return The child node id, or {@link #DEAD} when no such transition exists.
   */
  int step(int node, byte b) {
    final int direct = directStart[node];
    if (direct >= 0) {
      return directPool[direct + (b & 0xFF)];
    }
    final int to = childStart[node + 1];
    for (int edge = childStart[node]; edge < to; edge++) {
      if (labels[edge] == b) {
        return childNodes[edge];
      }
    }
    return DEAD;
  }

  /**
   * Returns the piece id accepted at a node.
   *
   * @param node The node id.
   * @return The id, or {@code -1} when the node accepts no piece.
   */
  int value(int node) {
    return values[node];
  }

  /**
   * Returns the byte length of the longest piece in this trie that is a prefix of
   * {@code input[from, inputLength)}.
   *
   * @param input       The UTF-8 input buffer; must not be {@code null}.
   * @param inputLength The number of valid bytes in {@code input}.
   * @param from        The offset to match from.
   * @return The matched length in bytes, or zero when no piece matches.
   */
  int longestMatch(byte[] input, int inputLength, int from) {
    int node = root();
    int longest = 0;
    for (int i = from; i < inputLength; i++) {
      node = step(node, input[i]);
      if (node == DEAD) {
        break;
      }
      if (value(node) >= 0) {
        longest = i - from + 1;
      }
    }
    return longest;
  }

  /**
   * Creates the exception reported wherever a vocabulary piece turns out to be defined twice,
   * keeping the message identical across all detection sites.
   *
   * @param piece The duplicated piece content.
   * @return The exception to throw.
   */
  static IllegalArgumentException duplicatePiece(String piece) {
    return new IllegalArgumentException("The piece '" + piece + "' is defined more than once.");
  }
}
