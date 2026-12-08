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
package opennlp.tools.stemmer.light;

import java.util.EnumSet;
import java.util.Set;

import opennlp.tools.util.ParamChecks;

/**
 * Base class of the Norwegian stemmers: it holds the written standards, the
 * {@link NorwegianVariety} values, whose endings a stemmer removes.
 */
abstract class AbstractNorwegianStemmer extends AbstractCodePointStemmer {

  private final boolean bokmaal;
  private final boolean nynorsk;

  /**
   * Initializes the stemmer for one or more written standards.
   *
   * @param first The first standard whose endings are removed. Must not be {@code null}.
   * @param more  Further standards. Must not be or contain {@code null}.
   * @throws IllegalArgumentException Thrown if {@code first} or {@code more} is
   *         {@code null}, or {@code more} contains {@code null}.
   */
  AbstractNorwegianStemmer(NorwegianVariety first, NorwegianVariety[] more) {
    ParamChecks.requireNonNullArg(first, "first");
    ParamChecks.requireNonNullArg(more, "more");
    final Set<NorwegianVariety> varieties = EnumSet.of(first);
    for (int i = 0; i < more.length; i++) {
      varieties.add(ParamChecks.requireNonNullArg(more[i], "more[" + i + "]"));
    }
    bokmaal = varieties.contains(NorwegianVariety.BOKMAAL);
    nynorsk = varieties.contains(NorwegianVariety.NYNORSK);
  }

  /**
   * Initializes a stemmer for the written standards of another one.
   *
   * @param template The stemmer whose standards are copied.
   */
  AbstractNorwegianStemmer(AbstractNorwegianStemmer template) {
    bokmaal = template.bokmaal;
    nynorsk = template.nynorsk;
  }

  /**
   * {@return {@code true} if the stemmer removes the endings of {@link NorwegianVariety#BOKMAAL}}
   */
  boolean usesBokmaal() {
    return bokmaal;
  }

  /**
   * {@return {@code true} if the stemmer removes the endings of {@link NorwegianVariety#NYNORSK}}
   */
  boolean usesNynorsk() {
    return nynorsk;
  }
}
