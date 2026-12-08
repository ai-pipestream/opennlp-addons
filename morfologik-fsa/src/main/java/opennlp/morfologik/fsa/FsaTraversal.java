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

package opennlp.morfologik.fsa;

import java.util.Arrays;
import java.util.BitSet;
import java.util.function.Consumer;
import java.util.function.IntPredicate;
import java.util.function.IntUnaryOperator;

import opennlp.tools.util.ParamChecks;

/** Validates and traverses encoded acyclic automata without recursive calls. */
final class FsaTraversal {

  private static final String ACTION = "action";

  private final int root;
  private final IntUnaryOperator firstArc;
  private final IntUnaryOperator nextArc;
  private final IntUnaryOperator destination;
  private final IntUnaryOperator label;
  private final IntPredicate accepting;

  /**
   * Validates reachable nodes and stores access to the immutable encoded data.
   *
   * @param root The root node, or zero for an empty automaton.
   * @param dataLength The encoded data length.
   * @param firstArc Access to a node's first arc.
   * @param nextArc Access to the next arc, or zero at a node's end.
   * @param destination Access to an arc's target, or zero for a terminal arc.
   * @param label Access to an arc's unsigned label byte.
   * @param accepting Tests whether an arc accepts a sequence.
   * @throws IllegalArgumentException Thrown if a cycle exists or encoded data is invalid.
   */
  FsaTraversal(int root, int dataLength, IntUnaryOperator firstArc,
      IntUnaryOperator nextArc, IntUnaryOperator destination,
      IntUnaryOperator label, IntPredicate accepting) {
    this.root = root;
    this.firstArc = firstArc;
    this.nextArc = nextArc;
    this.destination = destination;
    this.label = label;
    this.accepting = accepting;
    validate(dataLength);
  }

  /**
   * Checks byte ranges and cycles once per reachable node.
   *
   * @param dataLength The encoded data length.
   * @throws IllegalArgumentException Thrown if the automaton is malformed.
   */
  private void validate(int dataLength) {
    if (root == 0) {
      return;
    }
    final BitSet active = new BitSet();
    final BitSet complete = new BitSet();
    final Stack stack = new Stack();
    pushNode(stack, root, dataLength, active);
    while (!stack.isEmpty()) {
      final int arc = stack.arc();
      if (arc == 0) {
        final int node = stack.pop();
        active.clear(node);
        complete.set(node);
        continue;
      }
      label.applyAsInt(arc);
      stack.setArc(nextArc.applyAsInt(arc));
      final int target = destination.applyAsInt(arc);
      if (target != 0) {
        FsaFormat.requireRange(target, 1, dataLength);
        if (active.get(target)) {
          throw new IllegalArgumentException("FSA contains a cycle at byte " + target);
        }
        if (!complete.get(target)) {
          pushNode(stack, target, dataLength, active);
        }
      }
    }
  }

  /**
   * Adds a node to the current path.
   *
   * @param stack The current traversal.
   * @param node The node offset.
   * @param dataLength The encoded data length.
   * @param active Nodes on the current path.
   * @throws IllegalArgumentException Thrown if the node is outside the data.
   */
  private void pushNode(Stack stack, int node, int dataLength, BitSet active) {
    FsaFormat.requireRange(node, 1, dataLength);
    final int first = firstArc.applyAsInt(node);
    active.set(node);
    stack.push(node, first);
  }

  /**
   * Passes accepted sequences to an action using a per-call path and stack.
   *
   * @param action The action receiving a new array for each sequence. Must not be
   *               {@code null}.
   * @throws IllegalArgumentException Thrown if {@code action} is {@code null}.
   */
  void forEachSequence(Consumer<byte[]> action) {
    ParamChecks.requireNonNullArg(action, ACTION);
    if (root != 0) {
      forEachSequenceBelow(root, action);
    }
  }

  /**
   * Passes the remainder of every accepted sequence that starts with a prefix, walking the
   * prefix arc by arc instead of enumerating the whole automaton.
   *
   * @param prefix The leading bytes the sequences must have. Must not be {@code null} or empty.
   * @param action The action receiving a new array with the bytes after {@code prefix} for
   *               each such sequence; an empty array when {@code prefix} itself is accepted.
   *               Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code prefix} is {@code null} or empty, or
   *         {@code action} is {@code null}.
   */
  void forEachSuffix(byte[] prefix, Consumer<byte[]> action) {
    if (prefix == null || prefix.length == 0) {
      // ParamChecks.requireNonEmpty takes text and collections; this is its message for bytes.
      throw new IllegalArgumentException("prefix must not be null or empty");
    }
    ParamChecks.requireNonNullArg(action, ACTION);
    int node = root;
    for (int i = 0; i < prefix.length && node != 0; i++) {
      int arc = firstArc.applyAsInt(node);
      while (arc != 0 && (byte) label.applyAsInt(arc) != prefix[i]) {
        arc = nextArc.applyAsInt(arc);
      }
      if (arc == 0) {
        return;
      }
      node = destination.applyAsInt(arc);
      if (i == prefix.length - 1) {
        if (accepting.test(arc)) {
          action.accept(new byte[0]);
        }
        if (node != 0) {
          forEachSequenceBelow(node, action);
        }
      }
    }
  }

  /**
   * Passes the sequences accepted below a node, without the bytes that lead to the node.
   *
   * @param start The node to start from; must not be zero.
   * @param action The action receiving a new array for each sequence.
   */
  private void forEachSequenceBelow(int start, Consumer<byte[]> action) {
    final GrowableByteSequence path = new GrowableByteSequence();
    final Stack stack = new Stack();
    stack.push(start, firstArc.applyAsInt(start));
    while (!stack.isEmpty()) {
      final int arc = stack.arc();
      if (arc == 0) {
        stack.pop();
        if (!stack.isEmpty()) {
          path.pop();
        }
        continue;
      }
      stack.setArc(nextArc.applyAsInt(arc));
      path.push((byte) label.applyAsInt(arc));
      if (accepting.test(arc)) {
        action.accept(path.toByteArray());
      }
      final int target = destination.applyAsInt(arc);
      if (target == 0) {
        path.pop();
      } else {
        stack.push(target, firstArc.applyAsInt(target));
      }
    }
  }

  /** Node offsets and next arcs on the current path. */
  private static final class Stack {
    private static final int INITIAL_CAPACITY = 32;
    private int[] nodes = new int[INITIAL_CAPACITY];
    private int[] arcs = new int[INITIAL_CAPACITY];
    private int size;

    /** Creates an empty stack. */
    private Stack() {
    }

    /** {@return whether the path is empty} */
    private boolean isEmpty() {
      return size == 0;
    }

    /** {@return the next arc at the current node} */
    private int arc() {
      return arcs[size - 1];
    }

    /**
     * Sets the next arc at the current node.
     *
     * @param arc The next arc offset, or zero.
     */
    private void setArc(int arc) {
      arcs[size - 1] = arc;
    }

    /**
     * Adds a node to the path.
     *
     * @param node The node offset.
     * @param arc The first arc offset.
     */
    private void push(int node, int arc) {
      if (size == nodes.length) {
        nodes = Arrays.copyOf(nodes, size * 2);
        arcs = Arrays.copyOf(arcs, size * 2);
      }
      nodes[size] = node;
      arcs[size++] = arc;
    }

    /** {@return the node removed from the path} */
    private int pop() {
      return nodes[--size];
    }
  }
}
