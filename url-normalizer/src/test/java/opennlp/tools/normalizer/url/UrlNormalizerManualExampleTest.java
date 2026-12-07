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

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;

/**
 * Checks the example printed in the url-normalizer chapter of the add-ons manual.
 */
public class UrlNormalizerManualExampleTest {

  @Test
  void testManualExample() {
    CharSequenceNormalizer normalizer = BoundedUrlCharSequenceNormalizer.getInstance();
    Assertions.assertEquals("See  , or mail   today.",
        normalizer.normalize("See https://example.org:8080/a%20b, or mail me@example.org today.")
            .toString());
  }

  @Test
  void testFindAndMapExample() {
    BoundedUrlCharSequenceNormalizer normalizer = BoundedUrlCharSequenceNormalizer.getInstance();
    String text = "See https://example.org/a, mail me@example.org today.";
    List<String> printed = new ArrayList<>();
    for (Span span : normalizer.find(text)) {
      printed.add(span.getType() + " " + span.getCoveredText(text));
    }
    Assertions.assertEquals(List.of("url https://example.org/a", "email me@example.org"), printed);

    AlignedText aligned = normalizer.normalizeAligned(text);
    Assertions.assertEquals("See  , mail   today.", aligned.normalizedString());
    Assertions.assertEquals(new Span(4, 25), aligned.toOriginalSpan(4, 5));
  }
}
