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

import java.io.Serial;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.normalizer.AlignedText;
import opennlp.tools.util.normalizer.Alignment;
import opennlp.tools.util.normalizer.CharSequenceNormalizer;
import opennlp.tools.util.normalizer.CodePointSet;
import opennlp.tools.util.normalizer.OffsetAwareNormalizer;
import opennlp.tools.util.normalizer.UrlCharSequenceNormalizer;

/**
 * A {@link CharSequenceNormalizer} that replaces each {@code http} or {@code https} URL and
 * each email address with one space, taking a URL as a whole the way it is bounded in
 * running text.
 *
 * <p>A URL is a scheme, {@code ://}, and a body. The scheme is {@code http} or {@code https}
 * in any letter case and starts the text or follows a code point that is neither a letter,
 * a digit, nor one of {@code _ + - . :}, so the {@code https} inside {@code git+https://}
 * or {@code blob:https://} is not a URL of its own. The body runs to the end of the text or
 * to the first Unicode whitespace, control character, unpaired surrogate, initial or final
 * quotation mark (general category Pi or Pf, such as {@code \u201C} and {@code \u2019}), or
 * one of {@code < > "}; it therefore includes a port, userinfo, percent escapes, a bracketed
 * IPv6 host, and non-ASCII host names and paths. Trailing sentence punctuation
 * ({@code . , ; : ! ?}), a trailing apostrophe, and a closing bracket without its opening
 * bracket inside the body are not part of the URL.</p>
 *
 * <p>A URL with another scheme, such as {@code git+https://} or {@code ftp://}, is kept as it
 * is, and no email address is matched inside it. A scheme after a colon, as in
 * {@code blob:https://} or {@code view-source:http://}, starts no URL, so the text after it
 * is searched for addresses like running text: in {@code blob:https://user:pass@example.com/}
 * the address {@code pass@example.com} is replaced.</p>
 *
 * <p>Email addresses are matched as in {@link UrlCharSequenceNormalizer}: a maximal run of
 * {@code [-+_.0-9A-Za-z]} whose left neighbor is outside that set, an {@code @}, and a domain
 * run out of {@code [-.0-9A-Za-z]} that does not start with a dot and spans at least 2
 * chars. The local part may therefore start or end with a dot, and the domain takes a final
 * dot or hyphen with it, so the period after {@code me@example.com.} is replaced with the
 * address. {@link #withInternationalizedAddresses()} adds every non-ASCII letter, digit and
 * combining mark to both runs and takes U+3002, U+FF0E and U+FF61 as dots in the domain, so
 * {@code Jos\u00E9@example.com} is replaced as a whole.</p>
 *
 * <p>{@link #find(CharSequence)} reports each replaced URL and address as a typed
 * {@link Span}, and {@link #normalizeAligned(CharSequence)} maps each replacement space back
 * to what it replaced.</p>
 *
 * <p>Core's {@link UrlCharSequenceNormalizer} produces the default output as well since
 * 3.0.0, and under {@link opennlp.tools.util.CompatibilityMode#LEGACY} the ASCII-bounded
 * output the language detector models before 3.0.0 were trained with. This normalizer has no
 * compatibility mode and always removes whole URLs. A model trained with one normalizer must
 * be decoded with the same one. Instances are immutable and safe for concurrent use.</p>
 *
 * @see <a href="https://url.spec.whatwg.org/">WHATWG URL Standard</a>
 * @since 3.0.0
 */
public final class BoundedUrlCharSequenceNormalizer implements OffsetAwareNormalizer {

  @Serial
  private static final long serialVersionUID = -8092886326506692548L;

  /** The type of a {@link Span} that {@link #find(CharSequence)} reports for a URL. */
  public static final String TYPE_URL = "url";

  /** The type of a {@link Span} that {@link #find(CharSequence)} reports for an address. */
  public static final String TYPE_EMAIL = "email";

  private static final String SCHEME_SEPARATOR = "://";
  private static final String HTTP = "http";
  private static final String HTTPS = "https";

  /** The characters a scheme continues with after its first letter, per RFC 3986. */
  private static final CodePointSet SCHEME_BODY =
      MailAddressScan.ASCII_ALNUM.union(CodePointSet.of('+', '-', '.'));

  /** Code points that, before the scheme, make it part of a larger token. */
  private static final CodePointSet SCHEME_NEIGHBORS = CodePointSet.of('_', '+', '-', '.', ':');

  /** Delimiters that end a URL body besides whitespace and control characters. */
  private static final CodePointSet BODY_DELIMITERS = CodePointSet.of('<', '>', '"');

  /** Punctuation given back when it trails a URL. */
  private static final CodePointSet TRAILING_PUNCTUATION =
      CodePointSet.of('.', ',', ';', ':', '!', '?', '\'');

  private static final BoundedUrlCharSequenceNormalizer INSTANCE =
      new BoundedUrlCharSequenceNormalizer(false);

  private static final BoundedUrlCharSequenceNormalizer INTERNATIONALIZED =
      new BoundedUrlCharSequenceNormalizer(true);

  /** Whether email addresses may contain non-ASCII letters, digits and marks. */
  private final boolean internationalizedAddresses;

  private BoundedUrlCharSequenceNormalizer(boolean internationalizedAddresses) {
    this.internationalizedAddresses = internationalizedAddresses;
  }

  /** {@return the shared, stateless instance that matches ASCII email addresses} */
  public static BoundedUrlCharSequenceNormalizer getInstance() {
    return INSTANCE;
  }

  /**
   * Returns a normalizer that also matches internationalized email addresses: the local part
   * and the domain may contain any non-ASCII letter, digit or combining mark, as an address of
   * <a href="https://www.rfc-editor.org/rfc/rfc6531">RFC 6531</a> with a U-label domain may,
   * and the domain must span at least 2 code points. The full stop characters U+3002, U+FF0E
   * and U+FF61, which <a href="https://www.rfc-editor.org/rfc/rfc3490#section-3.1">RFC
   * 3490</a> defines as label separators, separate the labels of the domain like U+002E, so
   * {@code user@example\u3002com} is one address; after the last label they are left in the
   * text as punctuation. URLs are matched as before.
   *
   * <p>In text written without spaces between words, such as Chinese or Japanese, both runs
   * continue through the neighboring letters, and the domain also through a full stop that
   * is directly followed by more letters, so an address takes the adjacent words with it.
   * The default scan matches ASCII characters only, so there it replaces an ASCII address
   * without the neighboring words.</p>
   *
   * @return The shared instance that matches internationalized addresses.
   */
  public BoundedUrlCharSequenceNormalizer withInternationalizedAddresses() {
    return INTERNATIONALIZED;
  }

  /** {@return whether email addresses may contain non-ASCII letters, digits and marks} */
  public boolean internationalizedAddresses() {
    return internationalizedAddresses;
  }

  /**
   * {@inheritDoc}
   * URLs and email addresses are found in one pass, so an address inside a URL of any
   * scheme is not matched on its own. Returns {@code text} without copying when no URL or
   * address is replaced.
   */
  @Override
  public CharSequence normalize(CharSequence text) {
    final List<Span> found = scan(requireText(text));
    if (found.isEmpty()) {
      return text;
    }
    final StringBuilder out = new StringBuilder(text.length());
    int cursor = 0;
    for (final Span span : found) {
      out.append(text, cursor, span.getStart()).append(' ');
      cursor = span.getEnd();
    }
    return out.append(text, cursor, text.length()).toString();
  }

  /**
   * {@inheritDoc}
   * Each replacement space maps back to the whole URL or address it replaces.
   */
  @Override
  public AlignedText normalizeAligned(CharSequence text) {
    final List<Span> found = scan(requireText(text));
    final int length = text.length();
    final StringBuilder out = new StringBuilder(length);
    final Alignment.Builder alignment = new Alignment.Builder(length);
    int cursor = 0;
    for (final Span span : found) {
      out.append(text, cursor, span.getStart()).append(' ');
      alignment.equal(span.getStart() - cursor);
      alignment.replace(span.length(), 1);
      cursor = span.getEnd();
    }
    out.append(text, cursor, length);
    alignment.equal(length - cursor);
    return new AlignedText(text, out.toString(), alignment.build(length));
  }

  /**
   * Finds the URLs and email addresses that {@link #normalize(CharSequence)} replaces.
   *
   * @param text The text to search. Must not be {@code null}.
   * @return The spans in text order, typed {@link #TYPE_URL} or {@link #TYPE_EMAIL}, as an
   *         unmodifiable list. URLs with another scheme are not reported.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  public List<Span> find(CharSequence text) {
    return Collections.unmodifiableList(scan(requireText(text)));
  }

  private static CharSequence requireText(CharSequence text) {
    if (text == null) {
      throw new IllegalArgumentException("The text must not be null.");
    }
    return text;
  }

  /**
   * Finds each http or https URL and each email address in one pass.
   *
   * @param text The text. Must not be {@code null}.
   * @return The typed spans in text order, an empty list without allocation when none.
   */
  private List<Span> scan(CharSequence text) {
    final int length = text.length();
    List<Span> found = List.of();
    int i = 0;
    while (i < length) {
      final int bodyStart = schemeEnd(text, i);
      if (bodyStart != -1) {
        final int end = bodyEnd(text, bodyStart);
        if (end > bodyStart) {
          if (isHttpScheme(text, i, bodyStart - SCHEME_SEPARATOR.length())) {
            found = add(found, new Span(i, end, TYPE_URL));
          }
          i = end;
          continue;
        }
      }
      final int mailEnd = MailAddressScan.matchEnd(text, i, internationalizedAddresses);
      if (mailEnd > i) {
        found = add(found, new Span(i, mailEnd, TYPE_EMAIL));
        i = mailEnd;
        continue;
      }
      i += Character.charCount(Character.codePointAt(text, i));
    }
    return found;
  }

  private static List<Span> add(List<Span> found, Span span) {
    final List<Span> list = found.isEmpty() ? new ArrayList<>() : found;
    list.add(span);
    return list;
  }

  /**
   * Finds the end of a scheme and its separator that start at an index.
   *
   * @param text The text. Must not be {@code null}.
   * @param start The index the scheme must start at, inside the text.
   * @return The index after {@code ://}, or {@code -1} if no scheme with a left boundary
   *         starts there.
   */
  private int schemeEnd(CharSequence text, int start) {
    if (start > 0) {
      final int before = Character.codePointBefore(text, start);
      if (Character.isLetterOrDigit(before) || SCHEME_NEIGHBORS.contains(before)) {
        return -1;
      }
    }
    final int length = text.length();
    if (!StringUtil.isAsciiLetter(text.charAt(start))) {
      return -1;
    }
    int at = start + 1;
    while (at < length && SCHEME_BODY.contains(text.charAt(at))) {
      at++;
    }
    final int end = at + SCHEME_SEPARATOR.length();
    if (end > length) {
      return -1;
    }
    for (int k = 0; k < SCHEME_SEPARATOR.length(); k++) {
      if (text.charAt(at + k) != SCHEME_SEPARATOR.charAt(k)) {
        return -1;
      }
    }
    return end;
  }

  /**
   * Finds the end of a URL body that starts at an index.
   *
   * @param text The text. Must not be {@code null}.
   * @param bodyStart The index after the scheme separator.
   * @return The exclusive end of the body, or {@code bodyStart} if the body is empty.
   */
  private int bodyEnd(CharSequence text, int bodyStart) {
    final int length = text.length();
    int end = bodyStart;
    while (end < length) {
      final int codePoint = Character.codePointAt(text, end);
      if (endsBody(codePoint)) {
        break;
      }
      end += Character.charCount(codePoint);
    }
    return trimTrailing(text, bodyStart, end);
  }

  /**
   * Tests whether a code point ends a URL body.
   *
   * @param codePoint The code point, an unpaired surrogate read as its own code point included.
   * @return {@code true} for whitespace, a control character, an unpaired surrogate, an
   *         initial or final quotation mark, or a delimiter.
   */
  private boolean endsBody(int codePoint) {
    final int type = Character.getType(codePoint);
    return StringUtil.isUnicodeWhitespace(codePoint)
        || type == Character.CONTROL
        || type == Character.INITIAL_QUOTE_PUNCTUATION
        || type == Character.FINAL_QUOTE_PUNCTUATION
        || StringUtil.isUnpairedSurrogate(codePoint)
        || BODY_DELIMITERS.contains(codePoint);
  }

  /**
   * Gives back trailing punctuation and closing brackets that have no opening bracket inside
   * the body.
   *
   * @param text The text. Must not be {@code null}.
   * @param bodyStart The index the body starts at.
   * @param end The exclusive end of the body as scanned.
   * @return The exclusive end of the URL.
   */
  private int trimTrailing(CharSequence text, int bodyStart, int end) {
    int roundBalance = 0;
    int squareBalance = 0;
    int curlyBalance = 0;
    for (int i = bodyStart; i < end; i++) {
      switch (text.charAt(i)) {
        case '(' -> roundBalance++;
        case ')' -> roundBalance--;
        case '[' -> squareBalance++;
        case ']' -> squareBalance--;
        case '{' -> curlyBalance++;
        case '}' -> curlyBalance--;
        default -> { }
      }
    }
    while (end > bodyStart) {
      final char last = text.charAt(end - 1);
      if (TRAILING_PUNCTUATION.contains(last)) {
        end--;
      } else if (last == ')' && roundBalance < 0) {
        roundBalance++;
        end--;
      } else if (last == ']' && squareBalance < 0) {
        squareBalance++;
        end--;
      } else if (last == '}' && curlyBalance < 0) {
        curlyBalance++;
        end--;
      } else {
        break;
      }
    }
    return end;
  }

  /**
   * Tests whether the scheme between two indexes is {@code http} or {@code https} in any
   * letter case.
   *
   * @param text The text. Must not be {@code null}.
   * @param start The index the scheme starts at.
   * @param end The index after the scheme, where {@code ://} starts.
   * @return {@code true} if the scheme is {@code http} or {@code https}.
   */
  private boolean isHttpScheme(CharSequence text, int start, int end) {
    final int schemeLength = end - start;
    final String expected;
    if (schemeLength == HTTP.length()) {
      expected = HTTP;
    } else if (schemeLength == HTTPS.length()) {
      expected = HTTPS;
    } else {
      return false;
    }
    for (int k = 0; k < schemeLength; k++) {
      // The scheme is ASCII, so setting bit 0x20 lowercases a letter.
      if ((text.charAt(start + k) | 0x20) != expected.charAt(k)) {
        return false;
      }
    }
    return true;
  }

  /** {@return the shared instance with the same settings after deserialization} */
  @Serial
  private Object readResolve() {
    return internationalizedAddresses ? INTERNATIONALIZED : INSTANCE;
  }
}
