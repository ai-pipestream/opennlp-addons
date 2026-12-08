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

package opennlp.tools.pii;

import java.io.IOException;
import java.io.StringReader;
import java.security.SecureRandom;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.LayerKey;
import opennlp.tools.util.Span;

/**
 * Runs the Java listings of the PII manual chapter. Each test method holds the code of one
 * listing, copied into the chapter without changes, and is named after its section.
 */
public class PiiManualExampleTest {

  /** Selects the types a {@link CursorPiiExtractor} reports. */
  @Test
  void testIntroduction() {
    final PiiExtractor everything = new CursorPiiExtractor();
    final PiiExtractor cardsOnly = new CursorPiiExtractor(Set.of(PiiMention.TYPE_CARD));
    final String text = "Mail jane@example.com or charge 4111 1111 1111 1111.";

    Assertions.assertEquals(List.of(PiiMention.TYPE_EMAIL, PiiMention.TYPE_CARD),
        everything.extract(text).stream().map(PiiMention::type).toList());
    Assertions.assertEquals(List.of(new PiiMention(new Span(32, 51), PiiMention.TYPE_CARD,
        "4111111111111111")), cardsOnly.extract(text));
  }

  /** Annotates a document, reads the PII layer and masks the detected spans. */
  @Test
  void testAnnotatingAndMasking() {
    final String text =
        "Contact jane@example.com, call (555) 123-4567, or charge card 4111 1111 1111 1111.";
    final Document document = new PiiAnnotator(new CursorPiiExtractor())
        .annotate(Document.of(text));
    final List<Annotation<PiiMention>> mentions = document.get(PiiAnnotator.PII);
    final String masked = new Masker('*').mask(document, PiiAnnotator.PII);

    Assertions.assertEquals(List.of("jane@example.com", "5551234567", "4111111111111111"),
        mentions.stream().map(annotation -> annotation.value().normalized()).toList());
    Assertions.assertEquals(new Span(31, 45), mentions.get(1).span());
    Assertions.assertEquals(
        "Contact ****************, call **************, or charge card *******************.",
        masked);
  }

  /** Finds an email address next to a Unicode continuation and a trailing period. */
  @Test
  void testEmailAddresses() {
    final String text = "Skip user@example.com.é; contact User+tag@Example.COM.";
    final Document document = new PiiAnnotator(PiiPacks.contact()).annotate(Document.of(text));

    Assertions.assertEquals("User+tag@example.com",
        document.get(PiiAnnotator.PII).getFirst().value().normalized());
    Assertions.assertEquals("Skip user@example.com.é; contact ********************.",
        new Masker('*').mask(document, PiiAnnotator.PII));
    Assertions.assertEquals("Skip user@example.com.é; contact EMAIL-1.",
        new Pseudonymizer().rewrite(document).text());
  }

  /** Separates phone numbers from identifiers, amounts and lists of numbers. */
  @Test
  void testPhoneNumbers() {
    final PiiExtractor phones = PiiPacks.contact();
    final String text = "Call +1 (4155550123), (555) 123-4567 or 0221 12345-6. Not phones: "
        + "+014155550123, ISBN 0-306-40615-2, 001-555-123-4567, 1 234 567 890 people, "
        + "rows 1 2 3 4 5 6 7 8 9 10.";

    Assertions.assertEquals(List.of("+14155550123", "5551234567", "0221123456"),
        phones.extract(text).stream().map(PiiMention::normalized).toList());
    Assertions.assertEquals(new Span(5, 20), phones.extract(text).getFirst().span());
  }

  /** Accepts Unicode space separators and rejects format characters and non-ASCII digits. */
  @Test
  void testSeparatorsAndDigits() {
    final PiiExtractor cards = PiiPacks.payment();

    Assertions.assertEquals(new Span(5, 24),
        cards.extract("Card 4111\u00A01111\u00A01111\u00A01111.").getFirst().span());
    Assertions.assertTrue(cards.extract("Card 4111\u200B1111\u200B1111\u200B1111.").isEmpty());
    Assertions.assertTrue(cards.extract("Card ４１１１１１１１１１１１１１１１.").isEmpty());
  }

  /** Masks with a receipt-style policy and with the defaults for each type. */
  @Test
  void testMaskPolicies() {
    final String text =
        "Contact jane@example.com, call (555) 123-4567, or charge card 4111 1111 1111 1111.";
    final Document document = new PiiAnnotator(new CursorPiiExtractor())
        .annotate(Document.of(text));
    final MaskPolicy receipt = MaskPolicy.of('*').keepingFormat().keepingTrailing(4);

    Assertions.assertEquals(
        "Contact ****@******e.com, call (***) ***-4567, or charge card **** **** **** 1111.",
        new Masker(receipt).mask(document, PiiAnnotator.PII));
    Assertions.assertEquals(
        "Contact ****@*******.***, call (***) ***-****, or charge card **** **** **** 1111.",
        new Masker(MaskPolicies.byType()).mask(document, PiiAnnotator.PII));
  }

  /** Finds a UnionPay number and rejects dates and amounts that pass the Luhn check. */
  @Test
  void testPaymentCards() {
    final PiiExtractor payment = PiiPacks.payment();
    final Document document = new PiiAnnotator(payment)
        .annotate(Document.of("Card 8100 0000 0000 0028."));

    Assertions.assertEquals("Card **** **** **** 0028.",
        new Masker(MaskPolicies.byType()).mask(document, PiiAnnotator.PII));
    Assertions.assertTrue(payment.extract("Valid 2024-01-03 2024-02-03.").isEmpty());
    Assertions.assertTrue(payment.extract("Total 4 222 222 222 222 EUR.").isEmpty());
  }

  /** Finds a grouped IBAN, masks it and replaces it with a label. */
  @Test
  void testIbans() {
    final String account = "DE89 3704 0044 0532 0130 00";
    final Document document = new PiiAnnotator(PiiPacks.payment())
        .annotate(Document.of("Wire " + account + "; reference 1234."));

    Assertions.assertEquals("DE89370400440532013000",
        document.get(PiiAnnotator.PII).getFirst().value().normalized());
    Assertions.assertEquals("Wire " + "*".repeat(account.length()) + "; reference 1234.",
        new Masker('*').mask(document, PiiAnnotator.PII));
    Assertions.assertEquals("Wire IBAN-1; reference 1234.",
        new Pseudonymizer().rewrite(document).text());
  }

  /** Masks overlapping spans of 2 layers, independent of the layer order. */
  @Test
  void testMaskingLayers() {
    final LayerKey<String> left = LayerKey.of("left", String.class);
    final LayerKey<String> right = LayerKey.of("right", String.class);
    final Document document = Document.of("123456")
        .with(left, List.of(new Annotation<>(new Span(0, 4), "1234")))
        .with(right, List.of(new Annotation<>(new Span(2, 6), "3456")));
    final Masker masker = new Masker(MaskPolicy.of('*').keepingTrailing(2));

    Assertions.assertEquals("****56", masker.mask(document, List.of(right, left)));
    Assertions.assertEquals("****56", masker.mask(document, List.of(left, right)));
  }

  /** Extends a span that cuts a supplementary character to the complete character. */
  @Test
  void testSupplementaryCharacters() {
    final String text = "Code 😀42 sent";
    final PiiExtractor custom = value -> List.of(new PiiMention(new Span(6, 9), "code", "42"));
    final Document document = new PiiAnnotator(custom).annotate(Document.of(text));

    Assertions.assertEquals("Code **** sent", new Masker('*').mask(document, PiiAnnotator.PII));
    Assertions.assertEquals("Code CODE-1 sent", new Pseudonymizer().rewrite(document).text());
  }

  /** Finds IPv6, IPv4 and MAC addresses. */
  @Test
  void testNetworkAddresses() {
    final Document document = new PiiAnnotator(PiiPacks.network()).annotate(Document.of(
        "Peer [2001:db8::], host 192.0.2.1, MAC 02-1B-44-11-3A-B7."));

    Assertions.assertEquals(List.of("2001:db8::", "192.0.2.1", "02:1b:44:11:3a:b7"),
        document.get(PiiAnnotator.PII).stream()
            .map(annotation -> annotation.value().normalized()).toList());
    Assertions.assertEquals("Peer [**********], host *********, MAC *****************.",
        new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Finds URL credentials, a JWT and a GitHub installation token. */
  @Test
  void testCredentials() {
    final PiiExtractor secrets = PiiPacks.secrets();
    final String jwt = "eyAiYWxnIjogIkhTMjU2IiB9.e30.dGVzdA";
    final String installationToken = "ghs_12345_eyJhbGciOiJIUzI1NiJ9.e30." + "A-_".repeat(160);
    final Document document = new PiiAnnotator(secrets)
        .annotate(Document.of("Fetch s3://user:demo%40pass@example.invalid/model.bin"));

    Assertions.assertEquals("Fetch s3://****************@example.invalid/model.bin",
        new Masker('*').mask(document, PiiAnnotator.PII));
    Assertions.assertEquals(PiiMention.TYPE_JWT,
        secrets.extract("Bearer " + jwt).getFirst().type());
    Assertions.assertEquals(new PiiMention(new Span(7, 7 + installationToken.length()),
        PiiMention.TYPE_GITHUB_TOKEN, installationToken),
        secrets.extract("Bearer " + installationToken).getFirst());
  }

  /** Normalizes an Ethereum address to its EIP-55 form and masks the original text. */
  @Test
  void testCryptocurrencyAddresses() {
    final String address = "0X5AAEB6053F3E94C9B9A09F33669435E7EF1BEAED";
    final Document document = new PiiAnnotator(PiiPacks.crypto())
        .annotate(Document.of("Address: " + address + "."));

    Assertions.assertEquals("0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
        document.get(PiiAnnotator.PII).getFirst().value().normalized());
    Assertions.assertEquals("Address: " + "*".repeat(address.length()) + ".",
        new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Finds a synthetic ABA routing number. */
  @Test
  void testBankRoutingNumbers() {
    final Document document = new PiiAnnotator(PiiPacks.payment())
        .annotate(Document.of("Routing 001234561."));

    Assertions.assertEquals(PiiMention.TYPE_ABA_ROUTING,
        document.get(PiiAnnotator.PII).getFirst().value().type());
    Assertions.assertEquals("Routing *********.", new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Finds a grouped ITIN. */
  @Test
  void testUnitedStatesIdentifiers() {
    final Document document = new PiiAnnotator(PiiPacks.usIdentity())
        .annotate(Document.of("Tax ID 900-50-0000."));

    Assertions.assertEquals(PiiMention.TYPE_US_ITIN,
        document.get(PiiAnnotator.PII).getFirst().value().type());
    Assertions.assertEquals("Tax ID ***********.", new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Finds an NHS number and a German tax identifier. */
  @Test
  void testEuropeanIdentifiers() {
    final Document document = new PiiAnnotator(PiiPacks.euIdentity())
        .annotate(Document.of("NHS: 943 476 5919; IdNr: 65-929-970-489."));

    Assertions.assertEquals(List.of("9434765919", "65929970489"),
        document.get(PiiAnnotator.PII).stream()
            .map(annotation -> annotation.value().normalized()).toList());
    Assertions.assertEquals("NHS: ************; IdNr: **************.",
        new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Finds a labeled SIN and a labeled IMEI. */
  @Test
  void testLabeledIdentifiers() {
    final PiiExtractor labeled = new CompositePiiExtractor(PiiPacks.caIdentity(), PiiPacks.device());
    final Document document = new PiiAnnotator(labeled)
        .annotate(Document.of("SIN: 046 454 286; IMEI: 490154203237518."));

    Assertions.assertEquals("SIN: ***********; IMEI: ***************.",
        new Masker('*').mask(document, PiiAnnotator.PII));
    Assertions.assertTrue(labeled.extract("Order 046 454 286.").isEmpty());
  }

  /** Accepts a label within a window of words, in English and in Chinese. */
  @Test
  void testLabelWindows() {
    final PiiExtractor sins = new CaIdentityPiiExtractor(PiiLabelWindow.of(3).withLabels("NAS"));
    final PiiExtractor chinese = new CaIdentityPiiExtractor(
        PiiLabelWindow.of(5).withLabels("社会保险号"));

    Assertions.assertEquals(List.of("046454286", "130692544"),
        sins.extract("My SIN is 046 454 286, the NAS 130 692 544.").stream()
            .map(PiiMention::normalized).toList());
    Assertions.assertEquals(1, chinese.extract("我的社会保险号：046 454 286").size());
  }

  /** Runs the opt-in packs and a custom composite over one text. */
  @Test
  void testOptInDetectorsAndPacks() {
    final String text = "Deploy from 10.0.0.7 using AKIAIOSFODNN7EXAMPLE, ask jane@example.com.";
    final PiiExtractor custom = new CompositePiiExtractor(
        new CursorPiiExtractor(), new NetworkPiiExtractor());

    Assertions.assertEquals(
        List.of(PiiMention.TYPE_IPV4, PiiMention.TYPE_AWS_ACCESS_KEY, PiiMention.TYPE_EMAIL),
        PiiPacks.allStructured().extract(text).stream().map(PiiMention::type).toList());
    Assertions.assertEquals(List.of(PiiMention.TYPE_IPV4, PiiMention.TYPE_EMAIL),
        custom.extract(text).stream().map(PiiMention::type).toList());
  }

  /** Orders mentions with equal spans by type priority, not by pack order. */
  @Test
  void testTypePriority() {
    final PiiExtractor deviceAndPayment =
        new CompositePiiExtractor(PiiPacks.payment(), PiiPacks.device());
    final Document document = new PiiAnnotator(deviceAndPayment)
        .annotate(Document.of("IMEI: 490154203237518."));

    Assertions.assertEquals(List.of(PiiMention.TYPE_IMEI, PiiMention.TYPE_CARD),
        document.get(PiiAnnotator.PII).stream()
            .map(annotation -> annotation.value().type()).toList());
    Assertions.assertTrue(
        PiiTypePriority.rank(PiiMention.TYPE_IMEI) < PiiTypePriority.rank(PiiMention.TYPE_CARD));
    Assertions.assertEquals(PiiTypePriority.UNRANKED, PiiTypePriority.rank("codename"));
    Assertions.assertEquals("IMEI: IMEI-1.", new Pseudonymizer().rewrite(document).text());
  }

  /** Groups extractors into nested composites without changing the result. */
  @Test
  void testNestedComposites() {
    final PiiExtractor first = text -> List.of(new PiiMention(new Span(0, 3), "person", "Amy"));
    final PiiExtractor middle = text -> List.of(new PiiMention(new Span(1, 5), "custom", "my B"));
    final PiiExtractor last = text -> List.of(new PiiMention(new Span(4, 7), "person", "Bob"));
    final PiiExtractor combined = new CompositePiiExtractor(first,
        new CompositePiiExtractor(middle, last));
    final Document document = new PiiAnnotator(combined).annotate(Document.of("Amy Bob"));

    Assertions.assertEquals(3, document.get(PiiAnnotator.PII).size());
    Assertions.assertEquals("*******", new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Keeps both overlapping detections in a URL with credentials. */
  @Test
  void testOverlappingDetections() {
    final String address = "https://john:pass@example.com/path";
    final Document document = new PiiAnnotator(PiiPacks.allStructured())
        .annotate(Document.of(address));

    Assertions.assertEquals(List.of(
        new PiiMention(new Span(8, 17), PiiMention.TYPE_URL_CREDENTIAL, "john:pass"),
        new PiiMention(new Span(13, 29), PiiMention.TYPE_EMAIL, "pass@example.com")),
        document.get(PiiAnnotator.PII).stream().map(Annotation::value).toList());
    Assertions.assertEquals("https://*********************/path",
        new Masker('*').mask(document, PiiAnnotator.PII));
  }

  /** Drops allowed values from a composite that also reports a deny-list term. */
  @Test
  void testAllowAndDenyLists() {
    final String text = "Mail help@example.com or jane@corp.org about Bluebird, card 4111 1111 1111 1111.";
    final PiiAllowList allowed = PiiAllowList.of("4111 1111 1111 1111")
        .withGlob("*@example.com");
    final PiiExtractor extractor = new AllowListPiiExtractor(new CompositePiiExtractor(
        new CursorPiiExtractor(),
        new DenyListPiiExtractor("codename", List.of("Bluebird"))), allowed);

    Assertions.assertEquals(List.of(
        new PiiMention(new Span(25, 38), PiiMention.TYPE_EMAIL, "jane@corp.org"),
        new PiiMention(new Span(45, 53), "codename", "Bluebird")), extractor.extract(text));
  }

  /** Allows values by shape and ignoring case, and limits a list to one type. */
  @Test
  void testAllowListPatterns() {
    final String text = "Mail help@example.com or jane@corp.org, call (555) 123-4567 "
        + "or (212) 555-0199, card 4111 1111 1111 1111.";
    final PiiAllowList fictional = PiiAllowList.of("HELP@EXAMPLE.COM").ignoringCase()
        .withShape("(555) ddd-dddd");
    final PiiAllowList testCards = PiiAllowList.of("4111111111111111")
        .forTypes(PiiMention.TYPE_CARD);
    final PiiExtractor extractor = new AllowListPiiExtractor(new CursorPiiExtractor(),
        fictional, testCards);

    Assertions.assertEquals(List.of("jane@corp.org", "2125550199"),
        extractor.extract(text).stream().map(PiiMention::normalized).toList());
    Assertions.assertFalse(testCards.allows(
        new PiiMention(new Span(0, 16), PiiMention.TYPE_PHONE, "4111111111111111"),
        "4111111111111111"));
  }

  /** Reports caller-supplied names in Chinese, Latin and Devanagari text. */
  @Test
  void testDenyListWordBoundaries() {
    final PiiExtractor names = new DenyListPiiExtractor("person", List.of("王伟", "Jose", "राम"));
    final PiiExtractor codeNames = new DenyListPiiExtractor("codename", List.of("Bluebird"), true);

    Assertions.assertEquals(List.of("王伟", "Jose"),
        names.extract("我叫王伟。Ask Jose, not Jose\u0301 or the रामायण.").stream()
            .map(PiiMention::normalized).toList());
    Assertions.assertEquals(List.of(new PiiMention(new Span(4, 12), "codename", "Bluebird")),
        codeNames.extract("Did BLUEBIRD ship? Bluebirds did."));
  }

  /**
   * Reads a term list and uses it as a deny list.
   *
   * @throws IOException Thrown if reading the list fails.
   */
  @Test
  void testTermLists() throws IOException {
    final List<String> terms = PiiTermList.read(
        new StringReader("\uFEFF# code names\nBluebird\n\n  Atlas  \n"));
    final PiiExtractor codeNames = new DenyListPiiExtractor("codename", terms);

    Assertions.assertEquals(List.of("Bluebird", "Atlas"), terms);
    Assertions.assertEquals(2, codeNames.extract("Atlas and Bluebird").size());
  }

  /** Replaces mentions with numbered labels and stores the labels as a layer. */
  @Test
  void testPseudonymizing() {
    final String text = "Contact jane@example.com; jane@example.com replied to bob@example.com.";
    final PiiRewrite rewrite = new Pseudonymizer()
        .rewrite(text, new CursorPiiExtractor().extract(text));
    final Document labelled = Document.of(rewrite.text()).with(PiiAnnotator.PII,
        rewrite.mentions().stream()
            .map(mention -> new Annotation<>(mention.span(), mention)).toList());

    Assertions.assertEquals("Contact EMAIL-1; EMAIL-1 replied to EMAIL-2.", rewrite.text());
    Assertions.assertEquals(rewrite.text().indexOf("EMAIL-2"),
        rewrite.mapOffset(text.indexOf("bob@example.com")));
    Assertions.assertEquals(3, labelled.get(PiiAnnotator.PII).size());
    Assertions.assertEquals("ID-1 ID-2", new Pseudonymizer().rewrite("a b", List.of(
        new PiiMention(new Span(0, 1), "id", "a"),
        new PiiMention(new Span(2, 3), "ID", "b"))).text());
  }

  /** Maps offsets and annotations of the original text onto the rewritten text. */
  @Test
  void testOffsetMapping() {
    final String text = "Ask jane@example.com today";
    final PiiRewrite rewrite = new Pseudonymizer()
        .rewrite(text, new CursorPiiExtractor().extract(text));

    Assertions.assertEquals("Ask EMAIL-1 today", rewrite.text());
    Assertions.assertEquals(new Span(12, 17), rewrite.mapSpan(new Span(21, 26)));
    Assertions.assertTrue(rewrite.isExact(new Span(21, 26)));
    Assertions.assertEquals(new Span(4, 11), rewrite.mapSpan(new Span(9, 13)));
    Assertions.assertFalse(rewrite.isExact(new Span(9, 13)));
    Assertions.assertEquals(List.of(new Annotation<>(new Span(12, 17), "time")),
        rewrite.remap(List.of(new Annotation<>(new Span(21, 26), "time"))));
  }

  /** Derives the same keyed token for a value in separate documents. */
  @Test
  void testTokenizing() {
    final byte[] key = new byte[32];
    new SecureRandom().nextBytes(key);
    final HmacTokenizer tokenizer = new HmacTokenizer(key);
    final PiiAnnotator annotator = new PiiAnnotator(new CursorPiiExtractor());
    final Document first = annotator.annotate(Document.of("From jane@example.com"));
    final Document second = annotator.annotate(Document.of("To jane@example.com"));
    final String stable = tokenizer.token(PiiMention.TYPE_EMAIL, "jane@example.com");

    Assertions.assertEquals("EMAIL-".length() + 16, stable.length());
    Assertions.assertEquals("From " + stable, tokenizer.rewrite(first).text());
    Assertions.assertEquals("To " + stable, tokenizer.rewrite(second).text());
  }

  /** Counts mentions by type and escapes a colon of a custom type in the text form. */
  @Test
  void testAuditing() {
    final byte[] key = new byte[32];
    new SecureRandom().nextBytes(key);
    final HmacTokenizer tokenizer = new HmacTokenizer(key);
    final Document document = new PiiAnnotator(new CursorPiiExtractor())
        .annotate(Document.of("From jane@example.com to jane@example.com"));
    final PiiAuditReport report = PiiAuditReport.of(document, tokenizer);
    final PiiAuditReport custom = PiiAuditReport.of(
        List.of(new PiiMention(new Span(0, 1), "custom:id", "a")), tokenizer, 0);

    Assertions.assertEquals(2, report.total());
    Assertions.assertEquals(2, report.counts().get(PiiMention.TYPE_EMAIL));
    Assertions.assertEquals(1, report.distinctCounts().get(PiiMention.TYPE_EMAIL));
    Assertions.assertEquals(List.of(tokenizer.token(PiiMention.TYPE_EMAIL, "jane@example.com")),
        report.samples(PiiMention.TYPE_EMAIL));
    Assertions.assertEquals("custom\\u003aid: 1 mentions, 1 distinct", custom.toString());
  }

  /** Applies the calling-code, IBAN registry and top-level domain tables. */
  @Test
  void testReferenceData() {
    final PiiExtractor contact = PiiPacks.contact();
    final PiiExtractor payment = PiiPacks.payment();

    Assertions.assertEquals("+6834002", contact.extract("Call +683 4002 now.").getFirst().normalized());
    Assertions.assertTrue(contact.extract("Call +999 1234 5678 now.").isEmpty());
    Assertions.assertEquals(PiiMention.TYPE_IBAN,
        payment.extract("Wire NO9386011117947.").getFirst().type());
    Assertions.assertTrue(payment.extract("Wire DE45500105170123.").isEmpty());
    Assertions.assertTrue(contact.extract("Mail ops@build.internal.").isEmpty());
  }
}
