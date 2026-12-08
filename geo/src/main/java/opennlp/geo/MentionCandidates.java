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
package opennlp.geo;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.geo.Gazetteer;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.util.Span;

/**
 * The candidates of the location mentions of one document, ranked by
 * {@link CandidateRanking#BY_PRIOR}, so the winner does not depend on the gazetteer's own
 * return order, which the {@link Gazetteer} contract leaves as a best-effort ranking. Each
 * distinct mention text is looked up once, so a name repeated in the document costs one lookup.
 * An instance serves one {@code resolve} call and is not thread-safe.
 */
final class MentionCandidates {

  private final Gazetteer gazetteer;
  private final CharSequence text;
  private final Map<String, List<GazetteerEntry>> rankedByText = new HashMap<>();

  /**
   * Starts the lookups of one document.
   *
   * @param gazetteer The gazetteer to look the mentions up in.
   * @param text      The document text the mention spans index into.
   */
  MentionCandidates(Gazetteer gazetteer, CharSequence text) {
    this.gazetteer = gazetteer;
    this.text = text;
  }

  /**
   * Finds the candidates of one mention.
   *
   * @param mention The mention span, inside the text.
   * @return The candidates ranked by the population prior; the same list for every mention
   *     with the same text, and empty when the gazetteer knows none.
   * @throws IOException Thrown if the gazetteer fails.
   */
  List<GazetteerEntry> of(Span mention) throws IOException {
    final String mentionText = mention.getCoveredText(text).toString();
    List<GazetteerEntry> ranked = rankedByText.get(mentionText);
    if (ranked == null) {
      final List<GazetteerEntry> found = new ArrayList<>(gazetteer.lookup(mentionText));
      found.sort(CandidateRanking.BY_PRIOR);
      ranked = List.copyOf(found);
      rankedByText.put(mentionText, ranked);
    }
    return ranked;
  }
}
