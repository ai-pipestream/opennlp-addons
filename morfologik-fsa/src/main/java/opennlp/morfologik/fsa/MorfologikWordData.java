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

import opennlp.tools.util.ParamChecks;

/**
 * One analysis of a surface form in a Morfologik dictionary.
 *
 * @param lemma The decoded base form. Never {@code null}.
 * @param tag The decoded tag; empty for an entry stored without a tag. Never {@code null}.
 * @see MorfologikDictionary#lookup(CharSequence)
 * @since 3.0.0
 */
public record MorfologikWordData(String lemma, String tag) {

  /**
   * Validates the analysis.
   *
   * @throws IllegalArgumentException Thrown if {@code lemma} or {@code tag} is {@code null}.
   */
  public MorfologikWordData {
    ParamChecks.requireNonNullArg(lemma, "lemma");
    ParamChecks.requireNonNullArg(tag, "tag");
  }
}
