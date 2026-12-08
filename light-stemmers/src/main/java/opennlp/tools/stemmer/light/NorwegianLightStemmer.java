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

/*
 * This algorithm is updated based on code located at:
 * http://members.unine.ch/jacques.savoy/clef/
 *
 * Full copyright for that code follows:
 */
/*
 * Copyright (c) 2005, Jacques Savoy
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer. Redistributions in binary
 * form must reproduce the above copyright notice, this list of conditions and
 * the following disclaimer in the documentation and/or other materials
 * provided with the distribution. Neither the name of the author nor the names
 * of its contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

package opennlp.tools.stemmer.light;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.stemmer.Stemmer;
import opennlp.tools.stemmer.StemmerFactory;

/**
 * Light Stemmer for Norwegian.
 *
 * <p>The rules adapt those of the {@link SwedishLightStemmer} to the endings of Bokm&aring;l and
 * Nynorsk by hand. Unlike the light stemmers of the other languages, they have no published
 * evaluation.
 *
 * <p>Based on Apache Lucene's implementation.</p>
 *
 * <p>Instances are immutable, thread-safe, and implement {@link StemmerFactory}. The word may
 * use any case and composed or decomposed accents: it is lower-cased and composed to NFC before
 * the rules apply, so the stem is lower case NFC.</p>
 *
 * @see <a href="https://github.com/apache/lucene/blob/4965e8d4d960445a0522fae512c60c6d8f11fc29/lucene/analysis/common/src/java/org/apache/lucene/analysis/no/NorwegianLightStemmer.java">
 *     Apache Lucene NorwegianLightStemmer</a>
 * @since 3.0.0
 */
@ThreadSafe
public final class NorwegianLightStemmer extends AbstractNorwegianStemmer
    implements StemmerFactory {

  /**
   * Initializes the stemmer for one or more written standards.
   *
   * @param first The first standard whose endings are removed. Must not be {@code null}.
   * @param more  Further standards. Must not be or contain {@code null}.
   * @throws IllegalArgumentException Thrown if {@code first} or {@code more} is
   *         {@code null}, or {@code more} contains {@code null}.
   */
  public NorwegianLightStemmer(NorwegianVariety first, NorwegianVariety... more) {
    super(first, more);
  }

  /**
   * Initializes a stemmer for the written standards of another one.
   *
   * @param template The stemmer whose standards are copied.
   */
  private NorwegianLightStemmer(NorwegianLightStemmer template) {
    super(template);
  }

  /** {@inheritDoc} */
  @Override
  public Stemmer newStemmer() {
    return new NorwegianLightStemmer(this);
  }

  /** {@inheritDoc} */
  @Override
  int stem(int[] s, int len) {
    // Remove possessive -s (bilens -> bilen) and continue checking
    if (len > 4 && s[len - 1] == 's') len--;

    // Remove common endings, single-pass
    if (len > 7
        && ((endsWith(s, len, "heter") && usesBokmaal())
            || // general ending (hemmelig-heter -> hemmelig)
            (endsWith(s, len, "heten") && usesBokmaal())
            || // general ending (hemmelig-heten -> hemmelig)
            (endsWith(s, len, "heita")
                && usesNynorsk()))) // general ending (hemmeleg-heita -> hemmeleg)
      return len - 5;

    // Remove Nynorsk common endings, single-pass
    if (len > 8
        && usesNynorsk()
        && (endsWith(s, len, "heiter")
            || // general ending (hemmeleg-heiter -> hemmeleg)
            endsWith(s, len, "leiken")
            || // general ending (trygg-leiken -> trygg)
            endsWith(s, len, "leikar"))) // general ending (trygg-leikar -> trygg)
      return len - 6;

    // general endings (kristen-dom -> kristen, hemmelig-het -> hemmelig)
    if (len > 5
        && (endsWith(s, len, "dom") || (endsWith(s, len, "het") && usesBokmaal())))
      return len - 3;

    if (len > 6
        && usesNynorsk()
        && (endsWith(s, len, "heit")
            || // general ending (hemmeleg-heit -> hemmeleg)
            endsWith(s, len, "semd")
            || // general ending (verk-semd -> verk)
            endsWith(s, len, "leik"))) // general ending (trygg-leik -> trygg)
      return len - 4;

    if (len > 7
        && (endsWith(s, len, "elser")
            || // general ending (f\u00F8l-elser -> f\u00F8l)
            endsWith(s, len, "elsen"))) // general ending (f\u00F8l-elsen -> f\u00F8l)
      return len - 5;

    if (len > 6
        && ((endsWith(s, len, "ende") && usesBokmaal())
            || // (sov-ende -> sov)
            (endsWith(s, len, "ande") && usesNynorsk())
            || // (sov-ande -> sov)
            endsWith(s, len, "else")
            || // general ending (f\u00F8l-else -> f\u00F8l)
            (endsWith(s, len, "este") && usesBokmaal())
            || // adj (fin-este -> fin)
            (endsWith(s, len, "aste") && usesNynorsk())
            || // adj (fin-aste -> fin)
            (endsWith(s, len, "eren") && usesBokmaal())
            || // masc
            (endsWith(s, len, "aren") && usesNynorsk()))) // masc
      return len - 4;

    if (len > 5
        && ((endsWith(s, len, "ere") && usesBokmaal())
            || // adj (fin-ere -> fin)
            (endsWith(s, len, "are") && usesNynorsk())
            || // adj (fin-are -> fin)
            (endsWith(s, len, "est") && usesBokmaal())
            || // adj (fin-est -> fin)
            (endsWith(s, len, "ast") && usesNynorsk())
            || // adj (fin-ast -> fin)
            endsWith(s, len, "ene")
            || // masc/fem/neutr pl definite (hus-ene)
            (endsWith(s, len, "ane") && usesNynorsk()))) // masc pl definite (gut-ane)
      return len - 3;

    if (len > 4
        && (endsWith(s, len, "er")
            || // masc/fem indefinite
            endsWith(s, len, "en")
            || // masc/fem definite
            endsWith(s, len, "et")
            || // neutr definite
            (endsWith(s, len, "ar") && usesNynorsk())
            || // masc pl indefinite
            (endsWith(s, len, "st") && usesBokmaal())
            || // adj (billig-st -> billig)
            endsWith(s, len, "te"))) return len - 2;

    if (len > 3)
      switch (s[len - 1]) {
        case 'a': // fem definite
        case 'e': // to get correct stem for nouns ending in -e (kake -> kak, kaker -> kak)
        case 'n':
          return len - 1;
      }

    return len;
  }
}
