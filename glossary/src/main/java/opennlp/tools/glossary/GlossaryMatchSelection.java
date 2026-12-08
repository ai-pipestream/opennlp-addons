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

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;

/**
 * The registered entries of a matcher, and the selection of non-overlapping matches among
 * the hits on them, shared by the character and token matchers.
 */
final class GlossaryMatchSelection {

  /** The registered entries in registration order; hits index into this list. */
  private final List<GlossaryEntry> entries;

  /**
   * Validates and copies the registered entries.
   *
   * @param glossary The entries to match. Must not be {@code null} or empty, and no entry
   *                 may be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code glossary} is {@code null}, empty, or
   *         contains {@code null}.
   */
  GlossaryMatchSelection(Collection<GlossaryEntry> glossary) {
    ParamChecks.requireNonEmpty(glossary, "glossary");
    for (final GlossaryEntry entry : glossary) {
      if (entry == null) {
        throw new IllegalArgumentException("glossary must not contain null entries");
      }
    }
    this.entries = List.copyOf(glossary);
  }

  /** {@return the registered entries in registration order} */
  List<GlossaryEntry> entries() {
    return entries;
  }

  /**
   * Selects non-overlapping matches from hits already sorted by start and priority.
   * Zero-length spans use {@link Span#intersects(Span)} like other spans.
   *
   * @param hits The sorted hits with start, end, and registration index in positions 0 to 2.
   * @return The accepted matches in source order.
   */
  List<GlossaryMatch> select(List<int[]> hits) {
    final List<GlossaryMatch> matches = new ArrayList<>();
    int lastEnd = 0;
    for (final int[] hit : hits) {
      if (hit[0] >= lastEnd) {
        final Span span = new Span(hit[0], hit[1]);
        if (!matches.isEmpty() && matches.getLast().span().intersects(span)) {
          continue;
        }
        final GlossaryEntry entry = entries.get(hit[2]);
        matches.add(new GlossaryMatch(span, entry.id(), entry.term()));
        lastEnd = hit[1];
      }
    }
    return matches;
  }
}
