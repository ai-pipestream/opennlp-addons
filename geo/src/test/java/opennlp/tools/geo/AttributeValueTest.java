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
package opennlp.tools.geo;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.NullSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class AttributeValueTest {

  @Test
  void testHoldsComponents() {
    final AttributeValue value = new AttributeValue("Tokyo-to", "naturalearth", "adm1name");
    assertEquals("Tokyo-to", value.value());
    assertEquals("naturalearth", value.source());
    assertEquals("adm1name", value.notes());
  }

  @Test
  void testAcceptsEmptyNotes() {
    assertEquals("", new AttributeValue("v", "s", "").notes());
  }

  @ParameterizedTest
  @NullSource
  @ValueSource(strings = {"", " ", "\t", "\u00A0", "\u3000", "\u2028"})
  void testRejectsNullEmptyOrBlankValue(String value) {
    assertEquals("value must not be null or blank", assertThrows(IllegalArgumentException.class,
        () -> new AttributeValue(value, "s", "")).getMessage());
  }

  @ParameterizedTest
  @NullSource
  @ValueSource(strings = {"", " ", "\t", "\u00A0", "\u3000", "\u2028"})
  void testRejectsNullEmptyOrBlankSource(String source) {
    assertEquals("source must not be null or blank", assertThrows(IllegalArgumentException.class,
        () -> new AttributeValue("v", source, "")).getMessage());
  }

  @Test
  void testRejectsNullNotes() {
    assertEquals("notes must not be null", assertThrows(IllegalArgumentException.class,
        () -> new AttributeValue("v", "s", null)).getMessage());
  }
}
