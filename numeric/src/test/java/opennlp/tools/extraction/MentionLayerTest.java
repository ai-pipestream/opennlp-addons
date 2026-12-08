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

package opennlp.tools.extraction;

import java.math.BigDecimal;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.document.Document;
import opennlp.tools.money.MoneyAmount;
import opennlp.tools.money.MoneyAnnotator;
import opennlp.tools.util.Span;

/** Tests the checks of the shared mention layer that the annotator contracts do not reach. */
class MentionLayerTest {

  /** Both parameters are required. */
  @Test
  void testMissingParameters() {
    Assertions.assertEquals("key must not be null", Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new MentionLayer<MoneyAmount>(null, MoneyAmount::span)).getMessage());
    Assertions.assertEquals("spanOf must not be null", Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new MentionLayer<>(MoneyAnnotator.MONEY, null)).getMessage());
  }

  /** Each annotation covers the span of its mention and carries the mention. */
  @Test
  void testAnnotationsCoverTheirMentions() {
    final MentionLayer<MoneyAmount> layer = new MentionLayer<>(MoneyAnnotator.MONEY, MoneyAmount::span);
    final MoneyAmount amount = new MoneyAmount(new Span(4, 7), BigDecimal.TEN, "USD");
    final Document document = layer.with(Document.of("pay $10 now"), List.of(amount));
    Assertions.assertEquals(new Span(4, 7), document.get(MoneyAnnotator.MONEY).getFirst().span());
    Assertions.assertSame(amount, document.get(MoneyAnnotator.MONEY).getFirst().value());
  }
}
