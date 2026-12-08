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

package opennlp.tools.normalizer.url;

import org.junit.jupiter.api.Assertions;

/**
 * A text that fails the test once more than {@value #READS_PER_CHAR} character reads per char
 * of its length are made, so a scan that is not linear fails without a timing threshold.
 */
final class ReadBudget implements CharSequence {

  /** The character reads allowed per char of the text. */
  static final int READS_PER_CHAR = 32;

  private final String text;
  private int remaining;

  /**
   * Wraps a text with a fresh budget.
   *
   * @param text The text to read. Must not be {@code null}.
   */
  ReadBudget(String text) {
    this.text = text;
    remaining = READS_PER_CHAR * text.length();
  }

  @Override
  public int length() {
    return text.length();
  }

  @Override
  public char charAt(int index) {
    Assertions.assertTrue(remaining-- > 0, "The scan exceeded the linear character-read budget");
    return text.charAt(index);
  }

  @Override
  public CharSequence subSequence(int start, int end) {
    return text.subSequence(start, end);
  }

  @Override
  public String toString() {
    return text;
  }
}
