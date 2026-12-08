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

package opennlp.geo;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.geo.AttributeValue;
import opennlp.tools.geo.ContainmentChain;
import opennlp.tools.geo.GazetteerEntry;
import opennlp.tools.geo.GeoPoint;
import opennlp.tools.geo.GeoResolution;
import opennlp.tools.geo.GeoTestUtil;
import opennlp.tools.geo.GeocodeAnnotator;
import opennlp.tools.geo.PlaceAncestor;
import opennlp.tools.util.Span;
import opennlp.tools.util.WhitespaceMode;

/**
 * Tests containment chains from pre-built location layers.
 */
public class HierarchyAnnotatorTest {

  /** The failure of a null or blank join attribute key. */
  private static final String BLANK_KEY = "attributeKey must not be null or blank";

  /** @return The neighbourhood, borough and city used by the tests. */
  private ContainmentSpine spine() {
    return ContainmentSpine.builder()
        .add("85865587", "421205765", "Park Slope", "neighbourhood")
        .add("421205765", "85977539", "Brooklyn", "borough")
        .add("85977539", null, "New York", "locality")
        .build();
  }

  /**
   * Builds a location row whose annotation and resolution cover the same span.
   *
   * @param mention The mention span.
   * @param entry The resolved gazetteer entry.
   * @param confidence The resolution confidence.
   * @return The location annotation. Never {@code null}.
   */
  private Annotation<GeoResolution> location(Span mention, GazetteerEntry entry,
                                             double confidence) {
    return new Annotation<>(mention, new GeoResolution(mention, entry, confidence));
  }

  /** A resolved mention receives parent places on the original span. */
  @Test
  void testResolvedMentionsExpandIntoTheirChains() {
    final String text = "A stroll through Park Slope.";
    final Span mention = new Span(17, 27);
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(mention, GeoTestUtil.wofEntry("Park Slope", "US", "85865587"), 0.9)));

    final Document annotated = new HierarchyAnnotator(spine()).annotate(document);

    final List<Annotation<ContainmentChain>> chains =
        annotated.get(HierarchyAnnotator.CONTAINMENT);
    Assertions.assertEquals(1, chains.size());
    Assertions.assertEquals(mention, chains.get(0).span());
    Assertions.assertEquals(List.of("Brooklyn", "New York"),
        chains.get(0).value().ancestors().stream().map(PlaceAncestor::name).toList());
  }

  /** Missing attributes and unknown identifiers produce no chain. */
  @Test
  void testMentionsWithoutJoinIdOrChainAreOmitted() {
    final String text = "Atlantis and Brooklyn";
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(new Span(0, 8), GeoTestUtil.wofEntry("Atlantis", "US", null), 0.5),
            location(new Span(13, 21), GeoTestUtil.wofEntry("Brooklyn", "US", "77"), 0.5)));

    final Document annotated = new HierarchyAnnotator(spine()).annotate(document);

    Assertions.assertTrue(annotated.get(HierarchyAnnotator.CONTAINMENT).isEmpty());
  }

  /** A root place produces a present but empty containment layer. */
  @Test
  void testRootPlaceMentionGetsNoChain() {
    final String text = "New York in one line";
    final Span mention = new Span(0, 8);
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(mention, GeoTestUtil.wofEntry("New York", "US", "85977539"), 0.9)));

    final Document annotated = new HierarchyAnnotator(spine()).annotate(document);

    Assertions.assertTrue(annotated.layers().contains(HierarchyAnnotator.CONTAINMENT));
    Assertions.assertTrue(annotated.get(HierarchyAnnotator.CONTAINMENT).isEmpty());
  }

  /** Repeated mentions receive equal chains on distinct spans. */
  @Test
  void testTwoMentionsOfSamePlaceGetTwoIdenticalChains() {
    final String text = "From Park Slope to Park Slope.";
    final Span first = new Span(5, 15);
    final Span second = new Span(19, 29);
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(first, GeoTestUtil.wofEntry("Park Slope", "US", "85865587"), 0.9),
            location(second, GeoTestUtil.wofEntry("Park Slope", "US", "85865587"), 0.9)));

    final Document annotated = new HierarchyAnnotator(spine()).annotate(document);

    final List<Annotation<ContainmentChain>> chains =
        annotated.get(HierarchyAnnotator.CONTAINMENT);
    Assertions.assertEquals(2, chains.size());
    Assertions.assertEquals(first, chains.get(0).span());
    Assertions.assertEquals(second, chains.get(1).span());
    Assertions.assertEquals(chains.get(0).value(), chains.get(1).value());
    Assertions.assertEquals(new ContainmentChain(List.of(
        new PlaceAncestor("421205765", "Brooklyn", "borough"),
        new PlaceAncestor("85977539", "New York", "locality"))),
        chains.get(0).value());
  }

  /** The first candidate determines the chain for a mention. */
  @Test
  void testMultiCandidateMentionGetsOneChainFromTheBestCandidate() {
    final String text = "A week in Paris.";
    final Span mention = new Span(10, 15);
    final ContainmentSpine spine = ContainmentSpine.builder()
        .add("101", "102", "Paris", "locality")
        .add("102", null, "France", "country")
        .add("201", "202", "Paris", "locality")
        .add("202", null, "United States", "country")
        .build();
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(mention, GeoTestUtil.wofEntry("Paris", "FR", "101"), 0.7),
            location(mention, GeoTestUtil.wofEntry("Paris", "US", "201"), 0.3)));

    final Document annotated = new HierarchyAnnotator(spine).annotate(document);

    final List<Annotation<ContainmentChain>> chains =
        annotated.get(HierarchyAnnotator.CONTAINMENT);
    Assertions.assertEquals(1, chains.size());
    Assertions.assertEquals(mention, chains.get(0).span());
    Assertions.assertEquals(new ContainmentChain(List.of(
        new PlaceAncestor("102", "France", "country"))),
        chains.get(0).value());
  }

  /** A missing attribute on the first candidate prevents expansion of later candidates. */
  @Test
  void testUnexpandableBestCandidateSuppressesTheMentionsChain() {
    final String text = "A week in Paris.";
    final Span mention = new Span(10, 15);
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(mention, GeoTestUtil.wofEntry("Paris", "FR", null), 0.7),
            location(mention, GeoTestUtil.wofEntry("Paris", "US", "85865587"), 0.3)));

    final Document annotated = new HierarchyAnnotator(spine()).annotate(document);

    Assertions.assertTrue(annotated.get(HierarchyAnnotator.CONTAINMENT).isEmpty());
  }

  /** Null hierarchy and document arguments are rejected. */
  @Test
  void testNullHierarchyAndNullDocumentAreRejected() {
    final IllegalArgumentException hierarchy = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new HierarchyAnnotator(null));
    Assertions.assertEquals("hierarchy must not be null", hierarchy.getMessage());
    final IllegalArgumentException document = Assertions.assertThrows(
        IllegalArgumentException.class, () -> new HierarchyAnnotator(spine()).annotate(null));
    Assertions.assertEquals("document must not be null", document.getMessage());
  }

  /**
   * Blank keys, including no-break spaces, are rejected.
   *
   * @param attributeKey The invalid key.
   */
  @ParameterizedTest
  @NullAndEmptySource
  @ValueSource(strings = {" ", "\t", "\u00A0"})
  void testBlankAttributeKeyIsRejected(String attributeKey) {
    final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
        () -> new HierarchyAnnotator(spine(), attributeKey));
    Assertions.assertEquals(BLANK_KEY, e.getMessage());
  }

  /**
   * The blank check follows the Unicode White_Space property whatever the active
   * {@link WhitespaceMode}: U+0085 (next line) is not whitespace under the legacy
   * definition, but a key made of it is still blank.
   */
  @Test
  @ResourceLock(WhitespaceMode.MODE_PROPERTY)
  void testBlankAttributeKeyCheckIgnoresTheWhitespaceMode() {
    final WhitespaceMode previous = WhitespaceMode.current();
    try {
      WhitespaceMode.setActive(WhitespaceMode.LEGACY);
      final IllegalArgumentException e = Assertions.assertThrows(IllegalArgumentException.class,
          () -> new HierarchyAnnotator(spine(), "\u0085"));
      Assertions.assertEquals(BLANK_KEY, e.getMessage());
    } finally {
      WhitespaceMode.setActive(previous);
    }
  }

  /** A custom join key overrides the default key. */
  @Test
  void testCustomAttributeKeyJoinsOnThatAttribute() {
    final String text = "A stroll through Park Slope.";
    final Span mention = new Span(17, 27);
    final Map<String, AttributeValue> attributes = Map.of(
        GazetteerEntry.ATTRIBUTE_KEY_WHOSONFIRST, new AttributeValue("77", "test", "fixture"),
        GazetteerEntry.ATTRIBUTE_KEY_GEONAMES, new AttributeValue("85865587", "test", "fixture"));
    final GazetteerEntry entry = new GazetteerEntry("test", "Park Slope", "Park Slope",
        List.of(), new GeoPoint(0.0, 0.0), "US", List.of(), 1000,
        GazetteerEntry.FEATURE_CLASS_CITY, attributes);
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(location(mention, entry, 0.9)));

    final Document annotated =
        new HierarchyAnnotator(spine(), GazetteerEntry.ATTRIBUTE_KEY_GEONAMES).annotate(document);

    final List<Annotation<ContainmentChain>> chains =
        annotated.get(HierarchyAnnotator.CONTAINMENT);
    Assertions.assertEquals(1, chains.size());
    Assertions.assertEquals(List.of("Brooklyn", "New York"),
        chains.get(0).value().ancestors().stream().map(PlaceAncestor::name).toList());
    Assertions.assertTrue(new HierarchyAnnotator(spine())
        .annotate(document).get(HierarchyAnnotator.CONTAINMENT).isEmpty());
  }

  /** The annotator reads the locations layer and adds the containment layer. */
  @Test
  void testRequiresLocationsAndProvidesContainment() {
    final HierarchyAnnotator annotator = new HierarchyAnnotator(spine());
    Assertions.assertEquals(Set.of(GeocodeAnnotator.LOCATIONS), annotator.requires());
    Assertions.assertEquals(Set.of(HierarchyAnnotator.CONTAINMENT), annotator.provides());
  }

  /**
   * A table in Japanese joins on identifiers in that script: fields padded with an
   * ideographic space or a no-break space are trimmed when the table loads, the names
   * reach the chain unchanged, and a mention after a supplementary character keeps its
   * UTF-16 span.
   *
   * @param dir The directory the table is written to.
   * @throws IOException Thrown if writing or reading the table fails.
   */
  @Test
  void testJapaneseTableJoinsOnIdentifiersInThatScript(@TempDir Path dir) throws IOException {
    final Path table = dir.resolve("wards.tsv");
    Files.writeString(table, String.join("\n",
        "# id\tparent_id\tname\ttype",
        "\u3000新宿区\u3000\t東京都\t新宿区\tward",
        "東京都\t日本\u00A0\t東京都\tprefecture",
        "日本\t\t日本\tcountry",
        ""), StandardCharsets.UTF_8);
    final String key = "customer:ward";
    final GazetteerEntry shinjuku = new GazetteerEntry("customer", "13104", "新宿区",
        List.of(), new GeoPoint(35.6938, 139.7034), "JP", List.of(), 349000,
        GazetteerEntry.FEATURE_CLASS_CITY,
        Map.of(key, new AttributeValue("新宿区", "customer", "")));
    final String text = "\uD83D\uDDFE 新宿区で会議。";
    final Span mention = new Span(3, 6);
    Assertions.assertEquals("新宿区", mention.getCoveredText(text).toString());
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(location(mention, shinjuku, 0.9)));

    final Document annotated = new HierarchyAnnotator(
        ContainmentSpine.builder().addTable(table).build(), key).annotate(document);

    Assertions.assertEquals(List.of(new Annotation<>(mention, new ContainmentChain(List.of(
            new PlaceAncestor("東京都", "東京都", "prefecture"),
            new PlaceAncestor("日本", "日本", "country"))))),
        annotated.get(HierarchyAnnotator.CONTAINMENT));
  }

  /** The error names the missing input layer. */
  @Test
  void testAbsentLocationsLayerThrowsWithExactMessage() {
    final IllegalArgumentException e = Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> new HierarchyAnnotator(spine()).annotate(Document.of("bare")));
    Assertions.assertEquals(
        "document lacks the required layer opennlp:locations<GeoResolution>", e.getMessage());
  }

  /** Typed and untyped spans with matching offsets identify one mention. */
  @Test
  void testTypedAndUntypedSpansOverSameOffsetsAreOneMention() {
    final String text = "A stroll through Park Slope.";
    final Span typed = new Span(17, 27, "location");
    final Span untyped = new Span(17, 27);
    final Document document = Document.of(text)
        .with(GeocodeAnnotator.LOCATIONS, List.of(
            location(typed, GeoTestUtil.wofEntry("Park Slope", "US", "85865587"), 0.9),
            location(untyped, GeoTestUtil.wofEntry("Park Slope", "US", "421205765"), 0.4)));

    final Document annotated = new HierarchyAnnotator(spine()).annotate(document);

    final List<Annotation<ContainmentChain>> chains =
        annotated.get(HierarchyAnnotator.CONTAINMENT);
    Assertions.assertEquals(1, chains.size());
    Assertions.assertEquals(List.of("Brooklyn", "New York"),
        chains.get(0).value().ancestors().stream().map(PlaceAncestor::name).toList());
  }
}
