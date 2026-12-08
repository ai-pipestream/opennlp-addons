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

package opennlp.wordnet;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;

/**
 * One WordNet sense of a token, as {@link WordNetAnnotator} records it.
 *
 * @param lemma The lemma the token was looked up as, in the lexicon's lookup form: Unicode
 *              Normalization Form C, lowercased by code point, with one space for each run of
 *              underscores and whitespace. Never {@code null}.
 * @param pos The part of speech it was looked up as. Never {@code null}.
 * @param synset The synset of the sense. Never {@code null}.
 * @param senseRank The rank of the sense in the lexicon's sense order, {@code 0} for the most
 *                  salient. Never negative.
 * @since 3.0.0
 */
public record WordNetSense(String lemma, WordNetPOS pos, Synset synset, int senseRank) {

  /**
   * Validates the sense.
   *
   * @throws IllegalArgumentException Thrown if {@code lemma}, {@code pos} or {@code synset} is
   *         {@code null}, or {@code senseRank} is negative.
   */
  public WordNetSense {
    ParamChecks.requireNonNullArg(lemma, "lemma");
    ParamChecks.requireNonNullArg(pos, "pos");
    ParamChecks.requireNonNullArg(synset, "synset");
    ParamChecks.requireNonNegative(senseRank, "senseRank");
  }
}
