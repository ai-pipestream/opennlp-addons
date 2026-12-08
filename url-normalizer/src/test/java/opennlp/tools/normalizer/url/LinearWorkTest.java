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

import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Checks that the scan reads each char of long adversarial inputs a bounded number of times,
 * with {@link ReadBudget} in place of a timing threshold.
 */
class LinearWorkTest {

  private static final int LENGTH = 20_000;

  private static final BoundedUrlCharSequenceNormalizer ASCII =
      BoundedUrlCharSequenceNormalizer.getInstance();

  private static final BoundedUrlCharSequenceNormalizer INTERNATIONALIZED =
      ASCII.withInternationalizedAddresses();

  private static String fill(String piece) {
    return piece.repeat(LENGTH / piece.length());
  }

  /** Inputs that restart a scheme, body, local part or domain scan at many positions. */
  private static Stream<Arguments> inputs() {
    return Stream.of(
        Arguments.of("letters", fill("a")),
        Arguments.of("scheme chars", fill("a+")),
        Arguments.of("dotted letters", fill("a.")),
        Arguments.of("colons", fill("a:")),
        Arguments.of("schemes without a body", fill("http:// ")),
        Arguments.of("nested schemes", fill("http://")),
        Arguments.of("other schemes", fill("a:// ")),
        Arguments.of("bodies of punctuation", fill("x://" + ".".repeat(96) + " ")),
        Arguments.of("closers after a scheme", "x://" + fill(")")),
        Arguments.of("openers and closers", fill("(") + "http://x.y/" + fill(")")),
        Arguments.of("open brackets in the body", "http://" + fill("a(")),
        Arguments.of("at signs", fill("@")),
        Arguments.of("short domains", fill("a@")),
        Arguments.of("chained addresses", fill("ab@")),
        Arguments.of("dots before an at sign", fill(".") + "@x"),
        Arguments.of("hyphen address", fill("-") + "@" + fill("-")),
        Arguments.of("non-ASCII body", "http://" + fill("\u00E9")),
        Arguments.of("ideographs", fill("\u7528") + "@"),
        Arguments.of("ideograph addresses", fill("\u7528@")),
        Arguments.of("full stop run", "a@b" + fill("\u3002")),
        Arguments.of("full stop labels", "a@" + fill("b\u3002")),
        Arguments.of("addresses and full stops", fill("a@b\u3002")),
        Arguments.of("supplementary letters", fill("\uD835\uDC00") + "@x.y"),
        Arguments.of("combining marks", fill("e\u0301") + "@x.y"),
        Arguments.of("unpaired surrogates", fill("\uD800")),
        Arguments.of("unpaired surrogates after schemes", fill("http://\uDC00")));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("inputs")
  void testNormalizeReadsEachCharABoundedNumberOfTimes(String name, String text) {
    for (BoundedUrlCharSequenceNormalizer normalizer : new BoundedUrlCharSequenceNormalizer[] {
        ASCII, INTERNATIONALIZED}) {
      Assertions.assertEquals(normalizer.normalize(text).toString(),
          normalizer.normalize(new ReadBudget(text)).toString());
      Assertions.assertEquals(normalizer.find(text), normalizer.find(new ReadBudget(text)));
      Assertions.assertEquals(normalizer.normalize(text).toString(),
          normalizer.normalizeAligned(new ReadBudget(text)).normalizedString());
    }
  }

  @Test
  void testTheBudgetFailsAQuadraticScan() {
    final ReadBudget text = new ReadBudget(fill("a"));

    Assertions.assertThrows(AssertionError.class, () -> {
      for (int start = 0; start < text.length(); start++) {
        for (int i = start; i < text.length(); i++) {
          text.charAt(i);
        }
      }
    });
  }
}
