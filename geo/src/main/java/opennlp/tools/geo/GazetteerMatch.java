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

package opennlp.tools.geo;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.util.ParamChecks;

/**
 * One result of {@link Gazetteer#lookupFuzzy(CharSequence, FuzzyMetric, double, int)}: an entry
 * and the similarity of its closest name to the query. Instances are immutable and thread-safe.
 *
 * @param entry      The matching entry. Must not be {@code null}.
 * @param similarity The similarity of the entry's closest name to the query, in
 *                   {@code [0, 1]}; 1 for an exact match after folding.
 * @since 3.0.0
 */
@ThreadSafe
public record GazetteerMatch(GazetteerEntry entry, double similarity) {

  /**
   * Creates a match.
   *
   * @throws IllegalArgumentException Thrown if {@code entry} is {@code null}, or
   *     {@code similarity} is not in {@code [0, 1]} (including {@code NaN}).
   */
  public GazetteerMatch {
    ParamChecks.requireNonNullArg(entry, "entry");
    if (!(similarity >= 0.0 && similarity <= 1.0)) {
      throw new IllegalArgumentException("similarity must be in [0, 1], got: " + similarity);
    }
  }
}
