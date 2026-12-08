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

package opennlp.tools.assets;

import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.HexFormat;
import java.util.List;

import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.util.Span;
import opennlp.tools.util.normalizer.AlignedText;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs the listings of the embedded assets chapter, {@code assets.xml}. Each listing in
 * the chapter is the body of one test method here, copied verbatim, and each method is
 * named after the section that shows it.
 */
public class AssetsManualExampleTest {

  @Test
  void testIntroduction() {
    String text = "Logo: data:image/png;base64,"
        + "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAAAAAAAAAAAAAAAAAAAAAAAA"
        + "\nToken: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.AAAA";

    List<EmbeddedAsset> assets = new CursorAssetDetector().detect(text);

    assertEquals(2, assets.size());
    assertEquals("png", assets.get(0).format());
    assertEquals(new Span(6, 88), assets.get(0).span());
    assertEquals("jwt", assets.get(1).format());
    assertEquals(text.length(), assets.get(1).span().getEnd());
  }

  @Test
  void testDataUris() {
    String text = "An image data:image/png;base64,"
        + "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAAAAAAAAAAAAAAAAAAAAAAAA"
        + " follows.";

    AssetDetector detector = new CursorAssetDetector();
    EmbeddedAsset asset = detector.detect(text).get(0);

    assertEquals("png", asset.format());
    assertEquals("image/png", asset.mediaType());
    assertEquals(5, asset.width());
    assertEquals(7, asset.height());
    assertEquals(45, asset.decodedLength());
    assertEquals(new Span(9, 91), asset.span());
    assertEquals(new Span(31, 91), asset.payload());
    byte[] bytes = asset.decode(text);
    assertEquals(45, bytes.length);
    assertEquals((byte) 0x89, bytes[0]);
  }

  @Test
  void testDataUrisWithParameters() {
    String note = "data:Text/Plain;charset=UTF-8;base64,SGk=";

    EmbeddedAsset asset = new CursorAssetDetector().detect(note).get(0);

    assertEquals("Hi", new String(asset.decode(note), StandardCharsets.UTF_8));
    assertEquals("plain", asset.format());
    assertEquals("Text/Plain;charset=UTF-8", asset.mediaType());
    assertEquals(2, asset.decodedLength());
  }

  @Test
  void testBareBase64Runs() {
    String text = "A report pastes "
        + "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAAAAAAAAAAAAAAAAAAAAAAAA"
        + " into the body.";

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertEquals("png", asset.format());
    assertEquals("image/png", asset.mediaType());
    assertEquals(5, asset.width());
    assertEquals(7, asset.height());
    assertEquals(45, asset.decodedLength());
    assertEquals(asset.payload(), asset.span());
  }

  @Test
  void testBareBase64RunsWrapped() {
    byte[] pdf = "%PDF-1.7\n%Fieldwork report, page one of one\n"
        .repeat(3).getBytes(StandardCharsets.US_ASCII);
    String body = Base64.getMimeEncoder().encodeToString(pdf);
    String text = "Attachment:\r\n" + body + "\r\n-- end";

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertTrue(body.contains("\r\n"));
    assertEquals("pdf", asset.format());
    assertEquals(new Span(13, 13 + body.length()), asset.span());
    assertArrayEquals(pdf, asset.decode(text));
  }

  @Test
  void testRecognizedFormatsProject() {
    String project = "MPX;Fieldwork Planner;4.0;ANSI\r\n0;Survey schedule\r\n";
    String text = "data:;base64," + Base64.getEncoder().encodeToString(
        project.getBytes(StandardCharsets.US_ASCII));

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertEquals("mpx", asset.format());
    assertEquals("application/x-project", asset.mediaType());
    assertEquals(project, new String(asset.decode(text), StandardCharsets.US_ASCII));
  }

  @Test
  void testRecognizedFormatsCalendar() {
    String calendar = "begin:vcalendar\r\n"
        + "PRODID:-//Fieldwork Planner//EN\r\n"
        + "VERSION:2.0\r\nBEGIN:VEVENT\r\nUID:survey@example.org\r\n"
        + "DTSTAMP:20260907T090000Z\r\nDTSTART:20260908T100000Z\r\n"
        + "SUMMARY:Survey schedule\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";
    String text = "data:;base64," + Base64.getEncoder().encodeToString(
        calendar.getBytes(StandardCharsets.US_ASCII));

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertEquals("ics", asset.format());
    assertEquals("text/calendar", asset.mediaType());
    assertEquals(calendar, new String(asset.decode(text), StandardCharsets.US_ASCII));
  }

  @Test
  void testRecognizedFormatsSvg() {
    String svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 10 10'>"
        + "<circle cx='5' cy='5' r='4'/></svg>";
    String text = "data:;base64," + Base64.getEncoder().encodeToString(
        svg.getBytes(StandardCharsets.UTF_8));

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertEquals("svg", asset.format());
    assertEquals("image/svg+xml", asset.mediaType());
    assertEquals(svg, new String(asset.decode(text), StandardCharsets.UTF_8));
  }

  @Test
  void testRecognizedFormatsCaptions() {
    String captions = "\uFEFFWEBVTT\tTrail captions\n\n"
        + "00:00.000 --> 00:03.000\nTurn left at the bridge.\n";
    String text = "data:;base64,"
        + Base64.getEncoder().encodeToString(captions.getBytes(StandardCharsets.UTF_8));

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertEquals("vtt", asset.format());
    assertEquals("text/vtt", asset.mediaType());
    assertEquals(captions, new String(asset.decode(text), StandardCharsets.UTF_8));
  }

  @Test
  void testRecognizedFormatsEncodedPem() {
    String parameters = "-----BEGIN EC PARAMETERS-----\n"
        + "BggqhkjOPQMBBw==\n"
        + "-----END EC PARAMETERS-----\n";
    String encoded = Base64.getEncoder().encodeToString(
        parameters.getBytes(StandardCharsets.US_ASCII));

    EmbeddedAsset asset = new CursorAssetDetector().detect(encoded).get(0);

    assertEquals("pem-parameters", asset.format());
    assertEquals("application/x-x509-ec-parameters", asset.mediaType());
    assertEquals(parameters, new String(asset.decode(encoded), StandardCharsets.US_ASCII));
  }

  @Test
  void testPemEnvelopes() {
    String text = "Curve parameters:\n"
        + "-----BEGIN EC PARAMETERS-----\n"
        + "BggqhkjOPQMBBw==\n"
        + "-----END EC PARAMETERS-----\n";

    EmbeddedAsset asset = new CursorAssetDetector().detect(text).get(0);

    assertEquals("pem-parameters", asset.format());
    assertEquals("application/x-x509-ec-parameters", asset.mediaType());
    assertEquals(new Span(18, 92), asset.span());
    assertEquals("BggqhkjOPQMBBw==", asset.payload().getCoveredText(text).toString());
    assertEquals("06082a8648ce3d030107", HexFormat.of().formatHex(asset.decode(text)));
  }

  @Test
  void testJsonWebTokens() {
    String jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        + ".eyJzdWIiOiIxMjMifQ.AAAA";
    String text = "GET /callback/" + jwt + "?state=1";

    EmbeddedAsset token = new CursorAssetDetector().detect(text).get(0);

    assertEquals("jwt", token.format());
    assertEquals("application/jwt", token.mediaType());
    assertEquals(jwt, token.span().getCoveredText(text).toString());
    assertEquals("{\"sub\":\"123\"}", new String(token.decode(text), StandardCharsets.UTF_8));
  }

  @Test
  void testHexDumps() {
    String dump = "png = 89 50 4e 47 0d 0a 1a 0a 00 00 00 0d 49 48 44 52\n"
        + "      00 00 02 80 00 00 01 e0 08 06 00 00 00 e9 bd 4d 2b\n"
        + "faded scan, see above";

    CursorAssetDetector detector = new CursorAssetDetector().withHexDumps();
    EmbeddedAsset image = detector.detect(dump).get(0);

    assertEquals("png", image.format());
    assertEquals(EmbeddedAsset.Encoding.HEX, image.encoding());
    assertEquals(640, image.width());
    assertEquals(480, image.height());
    assertEquals(new Span(6, 110), image.span());
    assertEquals(33, image.decode(dump).length);
    assertTrue(new CursorAssetDetector().detect(dump).isEmpty());
  }

  @Test
  void testUnknownBase64() {
    String text = "key TiVEFzOv61+I6OuQyA1wCMQ7dFnIkpih9bz0zsJ/ExI= and the class"
        + " AbstractSingletonProxyFactoryBean2";

    List<EmbeddedAsset> assets = new CursorAssetDetector().withUnknownBase64().detect(text);

    assertEquals(1, assets.size());
    assertEquals("unknown", assets.get(0).format());
    assertEquals("application/octet-stream", assets.get(0).mediaType());
    assertEquals(new Span(4, 48), assets.get(0).span());
    assertEquals(32, assets.get(0).decodedLength());
    assertTrue(new CursorAssetDetector().detect(text).isEmpty());
  }

  @Test
  void testSoftLineBreaks() {
    String text = "iVBORw0KGgoAAAANSUhEUgAAAAUAAA=\r\n"
        + "AHCAYAAAAAAAAAAAAAAAAAAAAAAAAA";

    EmbeddedAsset asset = new CursorAssetDetector().withSoftLineBreaks().detect(text).get(0);

    assertEquals("png", asset.format());
    assertEquals(new Span(0, text.length()), asset.span());
    assertEquals(45, asset.decode(text).length);
    assertTrue(new CursorAssetDetector().detect(text).isEmpty());
  }

  @Test
  void testTheAssetsLayer() {
    String text = "An image data:image/png;base64,"
        + "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAAAAAAAAAAAAAAAAAAAAAAAA"
        + " follows.";

    Document document = new AssetAnnotator().annotate(Document.of(text));
    List<Annotation<EmbeddedAsset>> assets = document.get(AssetAnnotator.ASSETS);

    assertEquals("opennlp:assets", AssetAnnotator.ASSETS.id());
    assertEquals(1, assets.size());
    assertEquals(new Span(9, 91), assets.get(0).span());
    assertEquals("png", assets.get(0).value().format());

    AssetAnnotator hexAware = new AssetAnnotator(new CursorAssetDetector().withHexDumps());
    assertEquals(1, hexAware.annotate(Document.of(text)).get(AssetAnnotator.ASSETS).size());
  }

  @Test
  void testFoldingAssetsIntoText() {
    String text = "An image data:image/png;base64,"
        + "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAAAAAAAAAAAAAAAAAAAAAAAA"
        + " follows.";
    Document document = new AssetAnnotator().annotate(Document.of(text));

    AlignedText folded = new AssetFolder().fold(document);

    assertEquals("An image [png 5x7, 45 bytes] follows.", folded.normalizedString());
    assertEquals(new Span(9, 91), folded.toOriginalSpan(9, 28));
    assertEquals("follows", folded.toOriginalSpan(29, 36).getCoveredText(text).toString());
  }

  @Test
  void testDescribingBinaryContent() {
    String text = "An image data:image/png;base64,"
        + "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAAAAAAAAAAAAAAAAAAAAAAAA"
        + " follows.";
    Document document = new AssetAnnotator().annotate(Document.of(text));
    BinaryContentDescriber describer =
        (content, mediaType) -> "(" + mediaType + ", " + content.length + " bytes)";

    AlignedText described = new AssetFolder(annotation ->
        describer.describe(annotation.value().decode(text),
            annotation.value().mediaType())).fold(document);

    assertEquals("An image (image/png, 45 bytes) follows.", described.normalizedString());
  }
}
