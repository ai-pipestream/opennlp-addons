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

package opennlp.tools.formats.glossary;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import javax.xml.XMLConstants;
import javax.xml.parsers.ParserConfigurationException;
import javax.xml.parsers.SAXParserFactory;

import org.xml.sax.Attributes;
import org.xml.sax.InputSource;
import org.xml.sax.Locator;
import org.xml.sax.SAXException;
import org.xml.sax.SAXParseException;
import org.xml.sax.XMLReader;
import org.xml.sax.ext.DefaultHandler2;

import opennlp.tools.glossary.GlossaryEntry;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.model.UncloseableInputStream;

/**
 * Reads terms from TBX termbases (ISO 30042, TermBase eXchange). Supported elements
 * are recognized by local name in the ISO 30042 namespace or without a namespace: TBX&#160;2
 * ({@code termEntry}, {@code langSet}, {@code tig} or nested {@code ntig}) and
 * TBX&#160;3 ({@code conceptEntry}, {@code langSec}, {@code termSec}).
 *
 * <p>The configured language tag matches an equal {@code xml:lang} or a tag with
 * additional subtags, ignoring case. For example, {@code en} selects {@code en-US},
 * but {@code en-GB} does not select {@code en-US}. Terms in matching language sections
 * become entries with the term entry's identifier. A language not present in the file
 * produces an empty list.</p>
 *
 * <p>Terms are read only through the document's {@code text/body}, concept, language,
 * and term containers. Header, back-matter, and metadata subtrees are ignored, including
 * any term-like elements they contain. Inline text inside a selected term is retained,
 * and Unicode whitespace around it is trimmed. This reader does not validate the
 * complete TBX schema.</p>
 *
 * <p>The input encoding is detected as XML 1.0 specifies, from a byte order mark or the
 * encoding declaration, UTF-8 by default. A {@code DOCTYPE} is accepted, with internal
 * entity expansion enabled within the JDK's secure processing limits. External DTD
 * content is not loaded. External entity declarations, including unused ones, produce
 * {@link InvalidFormatException}. Entries without an unqualified {@code id} attribute,
 * blank terms in selected languages, malformed XML, and bytes that are invalid in the
 * input encoding also produce that exception, with the line and column of the problem in
 * its message. Problems are reported only through the exception; the XML parser writes
 * nothing to standard error. Input I/O failures propagate as {@link IOException}.</p>
 *
 * <p>Configuration is immutable. Concurrent calls with separate streams are supported.</p>
 *
 * @see <a href="https://www.iso.org/standard/62510.html">ISO 30042 (TBX)</a>
 * @since 3.0.0
 */
public final class TbxGlossaryReader implements GlossaryReader {

  private static final String TBX_NAMESPACE = "urn:iso:std:iso:30042:ed-2";
  private static final String DECLARATION_HANDLER =
      "http://xml.org/sax/properties/declaration-handler";
  private static final char SUBTAG_SEPARATOR = '-';

  /** The structural levels used to locate terms without entering metadata subtrees. */
  private enum Scope {
    ROOT, TEXT, BODY, ENTRY, LANGUAGE, NESTED_TERM, TERM_CONTAINER, TERM
  }

  /** The lowercased BCP 47 tag selecting which language sections to read. */
  private final String language;

  /** The lowercased tag followed by the subtag separator, matched as a prefix. */
  private final String languagePrefix;

  /**
   * Builds a reader for one language of a termbase.
   *
   * @param languageTag The BCP 47 tag of the language to read, for example {@code en}
   *                    or {@code en-US}. Must not be {@code null} or blank. Matching
   *                    is case-insensitive and by subtag prefix.
   * @throws IllegalArgumentException Thrown if {@code languageTag} is {@code null}
   *         or blank.
   */
  public TbxGlossaryReader(String languageTag) {
    ParamChecks.requireNonBlank(languageTag, "languageTag");
    this.language = StringUtil.toLowerCase(languageTag);
    this.languagePrefix = language + SUBTAG_SEPARATOR;
  }

  /** {@inheritDoc} */
  @Override
  public List<GlossaryEntry> read(InputStream in) throws IOException {
    ParamChecks.requireNonNullArg(in, "in");
    final TermCollector collector = new TermCollector();
    try {
      final XMLReader xml = createSecureParser();
      xml.setContentHandler(collector);
      xml.setDTDHandler(collector);
      xml.setEntityResolver(collector);
      xml.setErrorHandler(collector);
      xml.setProperty(DECLARATION_HANDLER, collector);
      // The parser closes its input when it ends; the caller owns the stream.
      xml.parse(new InputSource(new UncloseableInputStream(in)));
    } catch (SAXException e) {
      throw invalidContent(e);
    }
    return collector.entries;
  }

  /**
   * Reports a parsing failure as invalid content.
   *
   * @param failure The failure raised by the parser or by the term collector.
   * @return The collector's own exception, or one naming the parser's message and location.
   */
  private InvalidFormatException invalidContent(SAXException failure) {
    if (failure.getException() instanceof InvalidFormatException invalid) {
      return invalid;
    }
    if (failure instanceof SAXParseException located) {
      return new InvalidFormatException("malformed TBX content"
          + location(located.getLineNumber(), located.getColumnNumber())
          + ": " + located.getMessage(), failure);
    }
    return new InvalidFormatException("malformed TBX content: " + failure.getMessage(), failure);
  }

  /**
   * Formats a parser location for an error message.
   *
   * @param line The one-based line.
   * @param column The one-based column.
   * @return The location phrase.
   */
  private String location(int line, int column) {
    return " on line " + line + ", column " + column;
  }

  /**
   * Creates the JDK's built-in namespace-aware parser, with secure processing limits and
   * without access to external DTDs or schemas.
   *
   * @return The configured parser.
   * @throws SAXException Thrown if the parser does not support the configuration.
   */
  private XMLReader createSecureParser() throws SAXException {
    final SAXParserFactory factory = SAXParserFactory.newDefaultInstance();
    factory.setNamespaceAware(true);
    try {
      factory.setFeature(XMLConstants.FEATURE_SECURE_PROCESSING, true);
      final XMLReader xml = factory.newSAXParser().getXMLReader();
      xml.setProperty(XMLConstants.ACCESS_EXTERNAL_DTD, "");
      xml.setProperty(XMLConstants.ACCESS_EXTERNAL_SCHEMA, "");
      return xml;
    } catch (ParserConfigurationException e) {
      throw new IllegalStateException("the JDK XML parser rejects the secure configuration", e);
    }
  }

  /**
   * Identifies supported direct children at each TBX structural level.
   *
   * @param parent The enclosing structural level.
   * @param name The child's local name.
   * @return The child's level, or {@code null} for a subtree to ignore.
   */
  private Scope childScope(Scope parent, String name) {
    return switch (parent) {
      case ROOT -> "text".equals(name) ? Scope.TEXT : null;
      case TEXT -> "body".equals(name) ? Scope.BODY : null;
      case BODY -> "termEntry".equals(name) || "conceptEntry".equals(name) ? Scope.ENTRY : null;
      case ENTRY -> "langSet".equals(name) || "langSec".equals(name) ? Scope.LANGUAGE : null;
      case LANGUAGE -> switch (name) {
        case "tig", "termSec" -> Scope.TERM_CONTAINER;
        case "ntig" -> Scope.NESTED_TERM;
        default -> null;
      };
      case NESTED_TERM -> "termGrp".equals(name) ? Scope.TERM_CONTAINER : null;
      case TERM_CONTAINER -> "term".equals(name) ? Scope.TERM : null;
      case TERM -> null;
    };
  }

  /**
   * Distinguishes TBX elements from namespaced extension fields.
   *
   * @param namespace The element's namespace URI, empty for none.
   * @return Whether the element uses the TBX namespace or no namespace.
   */
  private boolean isTbxNamespace(String namespace) {
    return namespace.isEmpty() || TBX_NAMESPACE.equals(namespace);
  }

  /**
   * Compares language tags by equality or subtag prefix, ignoring case.
   *
   * @param xmlLang The {@code xml:lang} value of the section, possibly {@code null}.
   * @return {@code true} if the section belongs to the configured language.
   */
  private boolean matchesLanguage(String xmlLang) {
    if (xmlLang == null) {
      return false;
    }
    final String folded = StringUtil.toLowerCase(xmlLang);
    return folded.equals(language) || folded.startsWith(languagePrefix);
  }

  /**
   * Collects the terms of the selected language from the parser's events, for one read.
   * Element and text events walk the TBX structure; declaration and resolver events keep
   * external content out; error events end the read.
   */
  private final class TermCollector extends DefaultHandler2 {

    /** The entries found so far, in file order. */
    private final List<GlossaryEntry> entries = new ArrayList<>();

    /** The open structural elements, innermost first. */
    private final Deque<Scope> scopes = new ArrayDeque<>();

    /** The text of the term being read. */
    private final StringBuilder term = new StringBuilder();

    /** The parser's position, for error messages. */
    private Locator locator;

    /** The identifier of the enclosing term entry. */
    private String entryId;

    /** The open elements inside an ignored subtree, including its root. */
    private int ignoredDepth;

    /** The open inline elements inside the term being read. */
    private int inlineDepth;

    /** Where the term being read starts, for error messages. */
    private String termLocation;

    /** {@inheritDoc} */
    @Override
    public void setDocumentLocator(Locator documentLocator) {
      this.locator = documentLocator;
    }

    /** {@inheritDoc} */
    @Override
    public void startElement(String uri, String localName, String qName,
        Attributes attributes) throws SAXException {
      if (ignoredDepth > 0) {
        ignoredDepth++;
      } else if (scopes.peek() == Scope.TERM) {
        inlineDepth++;
      } else if (scopes.isEmpty()) {
        if (!("martif".equals(localName) || "tbx".equals(localName)) || !isTbxNamespace(uri)) {
          throw invalid("expected a TBX martif or tbx root element, found: "
              + (uri.isEmpty() ? localName : "{" + uri + "}" + localName));
        }
        scopes.push(Scope.ROOT);
      } else {
        final Scope child = isTbxNamespace(uri) ? childScope(scopes.peek(), localName) : null;
        if (child == null || child == Scope.LANGUAGE
            && !matchesLanguage(attributes.getValue(XMLConstants.XML_NS_URI, "lang"))) {
          ignoredDepth = 1;
          return;
        }
        if (child == Scope.ENTRY) {
          entryId = attributes.getValue(XMLConstants.NULL_NS_URI, "id");
          if (StringUtil.isUnicodeBlank(entryId)) {
            throw invalid("term entry must have a nonblank id attribute");
          }
        } else if (child == Scope.TERM) {
          term.setLength(0);
          termLocation = location(locator.getLineNumber(), locator.getColumnNumber());
        }
        scopes.push(child);
      }
    }

    /** {@inheritDoc} */
    @Override
    public void endElement(String uri, String localName, String qName) throws SAXException {
      if (ignoredDepth > 0) {
        ignoredDepth--;
      } else if (inlineDepth > 0) {
        inlineDepth--;
      } else if (scopes.pop() == Scope.TERM) {
        final String text = StringUtil.trimUnicodeWhitespace(term);
        if (StringUtil.isUnicodeBlank(text)) {
          throw new SAXException(new InvalidFormatException(
              "blank term in entry \"" + entryId + "\"" + termLocation));
        }
        entries.add(new GlossaryEntry(entryId, text));
      }
    }

    /** {@inheritDoc} */
    @Override
    public void characters(char[] ch, int start, int length) {
      if (ignoredDepth == 0 && scopes.peek() == Scope.TERM) {
        term.append(ch, start, length);
      }
    }

    /** {@inheritDoc} Rejects the declaration, used or not. */
    @Override
    public void externalEntityDecl(String name, String publicId, String systemId)
        throws SAXException {
      throw invalid("external entity declarations are not supported: " + name);
    }

    /** {@inheritDoc} Rejects the declaration, used or not. */
    @Override
    public void unparsedEntityDecl(String name, String publicId, String systemId,
        String notationName) throws SAXException {
      throw invalid("external entity declarations are not supported: " + name);
    }

    /**
     * {@inheritDoc} Gives every external resource, in practice the external DTD subset,
     * empty content, so that nothing is fetched.
     */
    @Override
    public InputSource resolveEntity(String name, String publicId, String baseURI,
        String systemId) {
      return new InputSource(new ByteArrayInputStream(new byte[0]));
    }

    /** {@inheritDoc} Ends the read. */
    @Override
    public void error(SAXParseException e) throws SAXParseException {
      throw e;
    }

    /** {@inheritDoc} Ends the read. */
    @Override
    public void fatalError(SAXParseException e) throws SAXParseException {
      throw e;
    }

    /**
     * Wraps invalid content found at the parser's position for the parser to propagate.
     *
     * @param problem The problem, without location.
     * @return The exception to throw.
     */
    private SAXException invalid(String problem) {
      return new SAXException(new InvalidFormatException(
          problem + location(locator.getLineNumber(), locator.getColumnNumber())));
    }
  }
}
