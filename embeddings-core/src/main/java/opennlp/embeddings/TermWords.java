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
package opennlp.embeddings;

import java.util.List;

import opennlp.tools.commons.Internal;
import opennlp.tools.util.ParamChecks;

/**
 * The word splitting of the term table, opened to the module's other packages so that a learned
 * term list is normalized exactly as the model matches it.
 */
@Internal
public final class TermWords {

  /** Not instantiable. */
  private TermWords() {
  }

  /**
   * {@return the letter-or-digit word runs of a text, each folded to lower case with
   * {@link opennlp.tools.util.StringUtil#toLowerCase(CharSequence)}}
   *
   * @param text The text to split. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  public static List<String> of(String text) {
    ParamChecks.requireNonNullArg(text, "text");
    return TermTable.foldedWords(text);
  }
}
