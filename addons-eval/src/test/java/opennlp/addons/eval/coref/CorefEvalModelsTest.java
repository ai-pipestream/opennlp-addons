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
package opennlp.addons.eval.coref;

import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.addons.eval.coref.CorefEvalModels.Mention;
import opennlp.tools.coref.CorefMention;
import opennlp.tools.document.Annotation;
import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CorefEvalModelsTest {

  /** {@return a chains annotation of a gold mention} */
  private static Annotation<CorefMention> mention(int start, int end, int chain) {
    return new Annotation<>(new Span(start, end),
        new CorefMention(chain, CorefMention.KIND_GOLD, CorefMention.NO_ENTITY));
  }

  @Test
  void testPartitionGroupsByChainAndDropsSingletons() {
    assertEquals(List.of(Set.of(new Mention(0, 4), new Mention(10, 13)),
        Set.of(new Mention(5, 9), new Mention(14, 17), new Mention(20, 22))),
        CorefEvalModels.partition(List.of(mention(0, 4, 0), mention(5, 9, 1),
            mention(10, 13, 0), mention(14, 17, 1), mention(18, 19, 2), mention(20, 22, 1))));
  }

  @Test
  void testPartitionOfOnlySingletonsIsEmpty() {
    assertEquals(List.of(), CorefEvalModels.partition(List.of(mention(0, 4, 0),
        mention(5, 9, 1))));
  }

  @Test
  void testPartitionKeepsASharedSpanWithTheLowestChain() {
    // The span 0-4 is filed under chain 1 first in the layer and under chain 0 after it. As
    // in the coref-formats harness, chain 0 keeps it; chain 1 is left a singleton.
    assertEquals(List.of(Set.of(new Mention(0, 4), new Mention(5, 9))),
        CorefEvalModels.partition(List.of(mention(0, 4, 1), mention(0, 4, 0), mention(5, 9, 0),
            mention(10, 13, 1))));
  }
}
