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
package opennlp.embeddings.cmdline;

/**
 * Formats the row counts that the summary lines of the embeddings tools print.
 */
final class TableSummary {

  /** Not instantiable. */
  private TableSummary() {
  }

  /**
   * {@return the rows of a model table, such as "6 rows" or "6 rows plus 1 term"} The term rows
   * are named only when there are some, and a count of one takes the singular.
   *
   * @param vocabularySize The number of vocabulary rows.
   * @param termCount      The number of term rows after them.
   */
  static String rows(int vocabularySize, int termCount) {
    final String rows = count(vocabularySize, "row");
    return termCount == 0 ? rows : rows + " plus " + count(termCount, "term");
  }

  /**
   * {@return a count followed by a noun, in the singular for one and the plural otherwise}
   *
   * @param count The count.
   * @param noun  The noun in the singular; its plural adds an "s".
   */
  private static String count(int count, String noun) {
    return count + " " + (count == 1 ? noun : noun + "s");
  }
}
