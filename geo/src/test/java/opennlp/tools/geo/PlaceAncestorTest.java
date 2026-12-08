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

import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class PlaceAncestorTest {

  @Test
  void testHoldsComponents() {
    final PlaceAncestor borough = new PlaceAncestor("421205765", "Brooklyn", "borough");
    assertEquals("421205765", borough.id());
    assertEquals("Brooklyn", borough.name());
    assertEquals("borough", borough.type());
  }

  /** A name in another script, including a supplementary-plane ideograph, is not blank. */
  @Test
  void testAcceptsNamesInAnyScript() {
    assertEquals("𠮷野", new PlaceAncestor("1", "𠮷野", "t").name());
    assertEquals("Москва", new PlaceAncestor("2", "Москва", "locality").name());
  }

  static Stream<Arguments> blankComponents() {
    return Stream.of(null, "", " ", "　", " ").flatMap(blank -> Stream.of(
        Arguments.of((Executable) () -> new PlaceAncestor(blank, "Brooklyn", "borough"),
            "id must not be null or blank"),
        Arguments.of((Executable) () -> new PlaceAncestor("1", blank, "borough"),
            "name must not be null or blank"),
        Arguments.of((Executable) () -> new PlaceAncestor("1", "Brooklyn", blank),
            "type must not be null or blank")));
  }

  @ParameterizedTest
  @MethodSource("blankComponents")
  void testRejectsANullOrBlankComponent(Executable create, String message) {
    assertEquals(message, assertThrows(IllegalArgumentException.class, create).getMessage());
  }
}
