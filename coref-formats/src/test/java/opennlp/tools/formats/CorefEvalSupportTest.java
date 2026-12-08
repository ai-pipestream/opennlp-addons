/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package opennlp.tools.formats;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;

public class CorefEvalSupportTest {

  @Test
  void testSplitOnPreservesEmptyFields() {
    Assertions.assertArrayEquals(new String[] {"a", "", "c", ""},
        CorefEvalSupport.splitOn("a,,c,", ','));
    assertRejects(IllegalArgumentException.class, "value must not be null",
        () -> CorefEvalSupport.splitOn(null, ','));
  }

  /** Asserts that {@code call} throws {@code type} with exactly {@code message}. */
  private static <T extends Throwable> T assertRejects(Class<T> type, String message,
      Executable call) {
    final T thrown = Assertions.assertThrows(type, call);
    Assertions.assertEquals(message, thrown.getMessage());
    return thrown;
  }
}
