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

package opennlp.tools.noise;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

/**
 * Tests that scoring stays linear on large inputs. A scorer that compares each token with
 * each exclusion, or tries the OCR repair at each position of a long core, takes minutes
 * on these inputs; a linear one takes milliseconds.
 */
public class NoiseLargeInputTest {

  /** The time a linear scan of every input needs, with a wide margin for slow machines. */
  private static final Duration LIMIT = Duration.ofSeconds(10);

  /** The number of tokens in the exclusion input. */
  private static final int TOKENS = 500_000;

  /**
   * Excludes every tenth token of a long text. Each run of nine damaged tokens merges into
   * one result, and no result crosses an excluded token.
   */
  @Test
  void testManyExclusionsAreLinear() {
    final String text = "bcdfg ".repeat(TOKENS);
    final List<Span> exclude = new ArrayList<>();
    // Listed from the end to the start: exclusions need not be ordered.
    for (int token = TOKENS - 10; token >= 0; token -= 10) {
      exclude.add(new Span(token * 6, token * 6 + 5));
    }

    final List<NoiseSpan> found =
        assertTimeoutPreemptively(LIMIT, () -> new StructuralNoiseScorer().score(text, exclude));

    assertEquals(TOKENS / 10, found.size());
    assertEquals(new NoiseSpan(new Span(6, 59), NoiseSpan.SEVERITY_DAMAGED, 0.5), found.get(0));
    assertEquals(new NoiseSpan(new Span(text.length() - 54, text.length() - 1),
        NoiseSpan.SEVERITY_DAMAGED, 0.5), found.get(found.size() - 1));
  }

  /**
   * A long core without other signals, with a dictionary: the repair is not tried, so the
   * scorer does not build a candidate as long as the core at each of its positions.
   */
  @Test
  void testLongCoreRepairIsLinear() {
    final StructuralNoiseScorer withDictionary =
        new StructuralNoiseScorer(Set.of("modern")::contains);
    final String token = "lo".repeat(200_000);

    assertEquals(List.of(),
        assertTimeoutPreemptively(LIMIT, () -> withDictionary.score(token, List.of())));
  }
}
