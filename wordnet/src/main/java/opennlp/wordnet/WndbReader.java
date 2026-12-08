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
package opennlp.wordnet;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;
import opennlp.tools.wordnet.LexicalKnowledgeBase;
import opennlp.tools.wordnet.Synset;
import opennlp.tools.wordnet.WordNetPOS;
import opennlp.tools.wordnet.WordNetRelation;

/**
 * Reads a Princeton WordNet database directory in the
 * <a href="https://wordnet.princeton.edu/documentation/wndb5wn">WNDB format</a>
 * ({@code index.noun}, {@code data.noun}, and the corresponding pairs for verbs, adjectives, and
 * adverbs) into a {@link LexicalKnowledgeBase}.
 *
 * <p>All eight index and data files must be present. License preamble lines (which begin with a
 * space in the released files) are skipped. {@code index.sense} is not read, and the
 * {@code *.exc} exception lists are the {@link MorphyLemmatizer} companion input, read
 * separately by {@link MorphyExceptions}.</p>
 *
 * <p>The files are read as ISO-8859-1, so every byte is one character and a data line's
 * character position is the byte offset its first field must state. Fields are separated by
 * the ASCII space and numbers use ASCII digits, as wndb(5WN) defines them.</p>
 *
 * <p>Synset ids use {@code wndb-}<i>offset</i>{@code -}<i>pos</i>, formed from the data file's
 * 8-digit byte offset and part-of-speech letter, for example {@code wndb-00001740-n}; the id is
 * opaque to consumers. Adjective satellite lines normalize to {@link WordNetPOS#ADJECTIVE}, the
 * syntactic markers the adjective files append ({@code (p)}, {@code (a)}, {@code (ip)}) are
 * stripped, and underscores in lemmas become spaces. Sense order per lemma follows the index
 * file's offset order, and every synset an index line names must list that lemma.</p>
 *
 * <p>Malformed content causes an {@link InvalidFormatException} naming the file and line; I/O
 * failures propagate as {@link IOException}. The returned lexicon is immutable and safe for
 * concurrent lookups.</p>
 *
 * @since 3.0.0
 */
public final class WndbReader {

  /** The WNDB pointer symbols this reader accepts, mapped to the contract relations. */
  private static final Map<String, WordNetRelation> POINTER_SYMBOLS = pointerSymbols();

  /** Pointer symbols used by index files, where instance and domain subtypes are collapsed. */
  private static final Set<String> INDEX_POINTER_SYMBOLS = Set.of(
      "!", "@", "~", "#m", "#s", "#p", "%m", "%s", "%p", "=", "+", "*", ">", "^",
      "$", "&", "<", "\\", ";", "-");

  /** The prefix used for every synset id returned by this reader. */
  private static final String SYNSET_ID_PREFIX = "wndb-";

  /** The failure detail for a synset offset field that is not exactly 8 digits. */
  private static final String MALFORMED_OFFSET = "Synset offset must be 8 digits, got: ";

  /** The wndb(5WN) field separator, which also opens every license preamble line. */
  private static final char FIELD_SEPARATOR = ' ';

  /** The highest lexicographer file number of the WordNet 3.0 lexnames file. */
  private static final int MAX_LEX_FILENUM = 44;

  /** The highest generic verb frame number of WordNet 3.0. */
  private static final int MAX_VERB_FRAME = 35;

  /** The database directory being read. */
  private final Path directory;

  /** The data-file synsets read so far, by id, in file order. */
  private final Map<String, RawSynset> rawSynsets = new LinkedHashMap<>();

  /** The index-file sense order per folded lemma key. */
  private final Map<InMemoryWordNetLexicon.LemmaKey, List<String>> senseOrder =
      new LinkedHashMap<>();

  /**
   * Starts reading one database directory.
   *
   * @param directory The database directory.
   */
  private WndbReader(Path directory) {
    this.directory = directory;
  }

  /**
   * Reads a WNDB database directory.
   *
   * @param directory The directory containing the eight index and data files. Must not be
   *                  {@code null} and must exist.
   * @return The loaded lexicon.
   * @throws IllegalArgumentException Thrown if {@code directory} is {@code null} or not a
   *     directory.
   * @throws InvalidFormatException Thrown if a database file is missing or any file is
   *     malformed; the message names the file and line.
   * @throws IOException Thrown if reading a file fails.
   */
  public static LexicalKnowledgeBase read(Path directory) throws IOException {
    ParamChecks.requireNonNullArg(directory, "directory");
    if (!Files.isDirectory(directory)) {
      throw new IllegalArgumentException(
          "directory does not exist or is not a directory: " + directory);
    }
    return new WndbReader(directory).load();
  }

  /**
   * Reads the data files, resolves their pointers and reads the index files.
   *
   * @return The loaded lexicon.
   * @throws IOException Thrown if a file is missing, malformed, or unreadable.
   */
  private LexicalKnowledgeBase load() throws IOException {
    for (final FilePos filePos : FilePos.values()) {
      final String fileName = "data." + filePos.suffix;
      parseLines(fileName, (line, offset, lineNumber) ->
          parseDataLine(new Tokenizer(line, fileName, lineNumber), offset, filePos));
    }
    final Map<String, Synset> synsetsById = resolve();
    for (final FilePos filePos : FilePos.values()) {
      final String fileName = "index." + filePos.suffix;
      parseLines(fileName, (line, offset, lineNumber) ->
          parseIndexLine(new Tokenizer(line, fileName, lineNumber), filePos));
    }
    return new InMemoryWordNetLexicon(synsetsById, senseOrder);
  }

  /** The four part-of-speech file pairs of a WNDB directory. */
  private enum FilePos {
    NOUN("noun", 'n', WordNetPOS.NOUN),
    VERB("verb", 'v', WordNetPOS.VERB),
    ADJECTIVE("adj", 'a', WordNetPOS.ADJECTIVE),
    ADVERB("adv", 'r', WordNetPOS.ADVERB);

    private final String suffix;
    private final char posChar;
    private final WordNetPOS pos;

    /**
     * Binds a part of speech to its file suffix and WNDB letter.
     *
     * @param suffix  The file suffix, for example {@code noun}.
     * @param posChar The WNDB part-of-speech letter.
     * @param pos     The mapped part of speech.
     */
    FilePos(String suffix, char posChar, WordNetPOS pos) {
      this.suffix = suffix;
      this.posChar = posChar;
      this.pos = pos;
    }
  }

  /** Parses one content line of a database file. */
  @FunctionalInterface
  private interface LineParser {

    /**
     * Parses one line.
     *
     * @param line       The line, without its line feed.
     * @param offset     The byte offset of the line's first character in the file.
     * @param lineNumber The 1-based line number.
     * @throws InvalidFormatException Thrown if the line is malformed.
     */
    void parse(String line, int offset, int lineNumber) throws InvalidFormatException;
  }

  /**
   * Reads a required database file and passes each content line to a parser, skipping empty
   * lines and the license preamble, whose lines begin with a space.
   *
   * @param fileName The file name within the database directory.
   * @param parser   The line parser.
   * @throws InvalidFormatException Thrown if the file is missing or a line is malformed.
   * @throws IOException Thrown if reading the file fails.
   */
  private void parseLines(String fileName, LineParser parser) throws IOException {
    final Path file = directory.resolve(fileName);
    if (!Files.isRegularFile(file)) {
      throw new InvalidFormatException("Missing WNDB database file: " + file);
    }
    // wndb(5WN) files are ISO-8859-1: each byte decodes to one character, so a character
    // position is the byte offset a data line states.
    final String content = Files.readString(file, StandardCharsets.ISO_8859_1);
    int lineNumber = 0;
    int lineStart = 0;
    while (lineStart < content.length()) {
      lineNumber++;
      int lineEnd = content.indexOf('\n', lineStart);
      if (lineEnd < 0) {
        lineEnd = content.length();
      }
      if (lineEnd > lineStart && content.charAt(lineStart) != FIELD_SEPARATOR) {
        parser.parse(content.substring(lineStart, lineEnd), lineStart, lineNumber);
      }
      lineStart = lineEnd + 1;
    }
  }

  /**
   * Parses one data-file synset line into a raw synset.
   *
   * @param tokens     The tokenizer over the line.
   * @param byteOffset The line's byte offset, matched against the line's own offset field.
   * @param filePos    The part-of-speech file pair.
   * @throws InvalidFormatException Thrown if the line is malformed or its offset field disagrees
   *     with its byte position.
   */
  private void parseDataLine(Tokenizer tokens, int byteOffset, FilePos filePos)
      throws InvalidFormatException {
    final String offsetField = tokens.next("synset_offset");
    if (tokens.offset(offsetField) != byteOffset) {
      throw tokens.malformed("Synset offset field " + offsetField
          + " disagrees with the actual byte position " + byteOffset);
    }
    final int lexicographerFile = tokens.nextFixedInt("lex_filenum", 10, 2);
    if (lexicographerFile > MAX_LEX_FILENUM) {
      throw tokens.malformed(
          "lex_filenum must be between 00 and 44, got: " + lexicographerFile);
    }
    final String ssType = tokens.next("ss_type (synset type)");
    final boolean validType = switch (filePos) {
      case ADJECTIVE -> "a".equals(ssType) || "s".equals(ssType);
      default -> ssType.length() == 1 && ssType.charAt(0) == filePos.posChar;
    };
    if (!validType) {
      throw tokens.malformed("Synset type " + ssType + " does not belong in " + tokens.fileName);
    }
    final int wordCount = tokens.nextFixedCount("w_cnt", 16, 2, "Word count");
    if (wordCount < 1) {
      throw tokens.malformed("Word count must be at least 1, got: " + wordCount);
    }
    final List<String> lemmas = new ArrayList<>(wordCount);
    for (int i = 0; i < wordCount; i++) {
      final String lemma = tokens.nextWord(filePos);
      tokens.nextFixedInt("lex_id", 16, 1);
      if (!lemmas.contains(lemma)) {
        lemmas.add(lemma);
      }
    }
    final int pointerCount = tokens.nextFixedCount("p_cnt", 10, 3, "Pointer count");
    final List<RawPointer> pointers = new ArrayList<>(pointerCount);
    for (int i = 0; i < pointerCount; i++) {
      final String symbol = tokens.next("pointer_symbol");
      final WordNetRelation relation = POINTER_SYMBOLS.get(symbol);
      if (relation == null) {
        throw tokens.malformed("Undeclared pointer symbol: " + symbol);
      }
      final String targetOffset = tokens.next("pointer synset_offset");
      tokens.offset(targetOffset);
      final char targetPos = tokens.nextPointerPos();
      final int sourceTarget = tokens.nextFixedInt("pointer source/target", 16, 4);
      final int sourceWord = sourceTarget >>> 8;
      final int targetWord = sourceTarget & 0xff;
      if (sourceWord > wordCount) {
        throw tokens.malformed("Pointer source word " + sourceWord
            + " exceeds word count " + wordCount);
      }
      if ((sourceWord == 0) != (targetWord == 0)) {
        throw tokens.malformed("Pointer source and target words must both be zero or nonzero");
      }
      pointers.add(new RawPointer(relation, synsetId(targetOffset, targetPos),
          targetWord, tokens.lineNumber));
    }
    if (filePos == FilePos.VERB) {
      final int frameCount = tokens.nextFixedCount("f_cnt", 10, 2, "Verb frame count");
      for (int i = 0; i < frameCount; i++) {
        final String marker = tokens.next("verb frame marker");
        if (!"+".equals(marker)) {
          throw tokens.malformed("Expected + before a verb frame, got: " + marker);
        }
        final int frameNumber = tokens.nextFixedInt("f_num", 10, 2);
        if (frameNumber < 1 || frameNumber > MAX_VERB_FRAME) {
          throw tokens.malformed("f_num must be between 01 and 35, got: " + frameNumber);
        }
        final int wordNumber = tokens.nextFixedInt("w_num", 16, 2);
        if (wordNumber > wordCount) {
          throw tokens.malformed("Verb frame word " + wordNumber
              + " exceeds word count " + wordCount);
        }
      }
    }
    final String gloss = tokens.gloss();
    final String id = synsetId(offsetField, filePos.posChar);
    rawSynsets.put(id, new RawSynset(id, filePos.pos, lemmas, gloss, pointers,
        tokens.fileName));
  }

  /**
   * Resolves the raw synsets into contract synsets, validating every pointer target.
   *
   * @return The contract synsets keyed by id.
   * @throws InvalidFormatException Thrown if a pointer targets a nonexistent synset or word.
   */
  private Map<String, Synset> resolve() throws InvalidFormatException {
    final Map<String, Synset> synsetsById =
        LinkedHashMap.newLinkedHashMap(rawSynsets.size());
    for (final RawSynset raw : rawSynsets.values()) {
      final Map<WordNetRelation, LinkedHashSet<String>> typed = new LinkedHashMap<>();
      for (final RawPointer pointer : raw.pointers) {
        final RawSynset target = rawSynsets.get(pointer.targetId);
        if (target == null) {
          throw malformed(raw.fileName, pointer.lineNumber, "Synset " + raw.id + " has a "
              + pointer.relation + " pointer to nonexistent synset " + pointer.targetId);
        }
        if (pointer.targetWord > target.lemmas.size()) {
          throw malformed(raw.fileName, pointer.lineNumber, "Pointer target word "
              + pointer.targetWord + " exceeds target word count " + target.lemmas.size());
        }
        // Share the synset table's id instance so only one copy of each id is retained.
        typed.computeIfAbsent(pointer.relation, unused -> new LinkedHashSet<>())
            .add(target.id);
      }
      final Map<WordNetRelation, List<String>> relations =
          LinkedHashMap.newLinkedHashMap(typed.size());
      for (final Map.Entry<WordNetRelation, LinkedHashSet<String>> entry : typed.entrySet()) {
        relations.put(entry.getKey(), List.copyOf(entry.getValue()));
      }
      synsetsById.put(raw.id, new Synset(raw.id, raw.pos, raw.lemmas, raw.gloss, relations));
    }
    return synsetsById;
  }

  /**
   * Parses one index-file line into a lemma's sense order.
   *
   * @param tokens  The tokenizer over the line.
   * @param filePos The part-of-speech file pair.
   * @throws InvalidFormatException Thrown if the line is malformed, references an unknown
   *     offset, or references a synset that does not list the lemma.
   */
  private void parseIndexLine(Tokenizer tokens, FilePos filePos) throws InvalidFormatException {
    final String lemma = tokens.next("lemma");
    final String pos = tokens.next("pos");
    if (pos.length() != 1 || pos.charAt(0) != filePos.posChar) {
      throw tokens.malformed("Index pos " + pos + " does not belong in " + tokens.fileName);
    }
    final int synsetCount = tokens.nextNonNegativeInt("synset count", "Synset count");
    if (synsetCount < 1) {
      throw tokens.malformed("Synset count must be at least 1, got: " + synsetCount);
    }
    final int pointerTypeCount = tokens.nextNonNegativeInt("pointer count", "Pointer count");
    final Set<String> pointerTypes = HashSet.newHashSet(pointerTypeCount);
    for (int i = 0; i < pointerTypeCount; i++) {
      // The summary symbols are informational; the data file's pointers are authoritative.
      final String symbol = tokens.next("ptr_symbol (pointer symbol)");
      if (!INDEX_POINTER_SYMBOLS.contains(symbol)) {
        throw tokens.malformed("Undeclared pointer symbol: " + symbol);
      }
      if (!pointerTypes.add(symbol)) {
        throw tokens.malformed("Duplicate pointer symbol: " + symbol);
      }
    }
    final int senseCount = tokens.nextNonNegativeInt("sense count", "Sense count");
    if (senseCount != synsetCount) {
      throw tokens.malformed("Sense count " + senseCount
          + " does not match synset count " + synsetCount);
    }
    final int taggedSenseCount = tokens.nextNonNegativeInt(
        "tagged-sense count", "Tagged-sense count");
    if (taggedSenseCount > senseCount) {
      throw tokens.malformed("Tagged-sense count " + taggedSenseCount
          + " exceeds sense count " + senseCount);
    }
    if (synsetCount > tokens.remainingFixedWidthFields(8)) {
      throw tokens.malformed("Synset count " + synsetCount
          + " exceeds the available offset fields");
    }
    final String foldedLemma = LemmaFolding.fold(lemma);
    final List<String> order = new ArrayList<>(synsetCount);
    for (int i = 0; i < synsetCount; i++) {
      final String offset = tokens.next("synset_offset");
      tokens.offset(offset);
      final String synsetId = synsetId(offset, filePos.posChar);
      final RawSynset synset = rawSynsets.get(synsetId);
      if (synset == null) {
        throw tokens.malformed("Lemma " + lemma + " references offset " + offset
            + " with no data." + filePos.suffix + " line");
      }
      if (!synset.lists(foldedLemma)) {
        throw tokens.malformed("Lemma " + lemma + " references offset " + offset
            + " whose data." + filePos.suffix + " line does not list it");
      }
      if (order.contains(synsetId)) {
        throw tokens.malformed("Duplicate synset offset " + offset);
      }
      order.add(synsetId);
    }
    tokens.requireEnd("synset offsets");
    final InMemoryWordNetLexicon.LemmaKey key =
        InMemoryWordNetLexicon.LemmaKey.of(lemma, filePos.pos);
    final List<String> existing = senseOrder.get(key);
    if (existing == null) {
      senseOrder.put(key, order);
    } else {
      // Two index lemmas can fold to one key; keep first-listed order and append the rest.
      for (final String synsetId : order) {
        if (!existing.contains(synsetId)) {
          existing.add(synsetId);
        }
      }
    }
  }

  /**
   * Builds a synset id in this reader's scheme: the {@code wndb-} prefix, the 8-digit data-file
   * byte offset, a hyphen, and the part-of-speech letter, for example {@code wndb-00001740-n}.
   *
   * @param offset  The 8-digit synset offset field.
   * @param posChar The WNDB part-of-speech letter.
   * @return The synset id.
   */
  private String synsetId(String offset, char posChar) {
    return SYNSET_ID_PREFIX + offset + '-' + posChar;
  }

  /**
   * Builds a malformed-file exception naming the file and line.
   *
   * @param fileName   The file name.
   * @param lineNumber The 1-based line number.
   * @param message    The failure detail.
   * @return The exception to throw.
   */
  private InvalidFormatException malformed(String fileName, int lineNumber, String message) {
    return new InvalidFormatException(
        "Malformed WNDB file " + fileName + " at line " + lineNumber + ": " + message);
  }

  /**
   * A cursor over one line's space-separated fields. The ASCII space is deliberate: wndb(5WN)
   * defines U+0020 as the field separator and gloss padding, and lemmas encode their own spaces
   * as underscores, so other whitespace can only appear inside a gloss, which is kept verbatim.
   * Numbers are ASCII digits, as wndb(5WN) writes them.
   */
  private final class Tokenizer {

    private final String line;
    private final String fileName;
    private final int lineNumber;
    private int position;

    /**
     * Creates a tokenizer over one line.
     *
     * @param line       The line to tokenize.
     * @param fileName   The file name, for error reporting.
     * @param lineNumber The 1-based line number.
     */
    private Tokenizer(String line, String fileName, int lineNumber) {
      this.line = line;
      this.fileName = fileName;
      this.lineNumber = lineNumber;
    }

    /**
     * Reads the next space-separated field.
     *
     * @param field The field name, for error reporting.
     * @return The field value.
     * @throws InvalidFormatException Thrown if the line is truncated before the field.
     */
    private String next(String field) throws InvalidFormatException {
      skipSeparators();
      if (position >= line.length()) {
        throw malformed("Truncated line, missing field: " + field);
      }
      final int start = position;
      while (position < line.length() && line.charAt(position) != FIELD_SEPARATOR) {
        position++;
      }
      return line.substring(start, position);
    }

    /** Moves past the field separators at the current position. */
    private void skipSeparators() {
      while (position < line.length() && line.charAt(position) == FIELD_SEPARATOR) {
        position++;
      }
    }

    /**
     * Reads the next word field and cleans it into a lemma: strips the adjective syntactic
     * markers ({@code (p)}, {@code (a)}, {@code (ip)}) and turns underscores into spaces.
     *
     * @param filePos The part-of-speech file being parsed.
     * @return The cleaned lemma.
     * @throws InvalidFormatException Thrown if the word is empty or made only of underscores,
     *     contains an unknown marker, or uses an adjective marker outside {@code data.adj}.
     */
    private String nextWord(FilePos filePos) throws InvalidFormatException {
      final String word = next("word");
      String cleaned = word;
      if (cleaned.endsWith(")")) {
        final int open = cleaned.lastIndexOf('(');
        final String marker = open < 0 ? "" : cleaned.substring(open);
        if (!"(p)".equals(marker) && !"(a)".equals(marker) && !"(ip)".equals(marker)) {
          throw malformed("Unknown syntactic marker on word: " + word);
        }
        if (filePos != FilePos.ADJECTIVE) {
          throw malformed("Syntactic marker " + marker + " is only valid in data.adj");
        }
        cleaned = cleaned.substring(0, open);
      }
      if (cleaned.isEmpty()) {
        throw malformed("Empty word field");
      }
      if (LemmaFolding.fold(cleaned).isEmpty()) {
        throw malformed("Blank word field: " + word);
      }
      return cleaned.replace('_', ' ');
    }

    /**
     * Parses an 8-digit synset offset field.
     *
     * @param offset The offset field.
     * @return The offset as an integer.
     * @throws InvalidFormatException Thrown if the field is not 8 ASCII digits.
     */
    private int offset(String offset) throws InvalidFormatException {
      if (offset.length() != 8) {
        throw malformed(MALFORMED_OFFSET + offset);
      }
      int value = 0;
      for (int i = 0; i < 8; i++) {
        final char c = offset.charAt(i);
        if (!StringUtil.isAsciiDigit(c)) {
          throw malformed(MALFORMED_OFFSET + offset);
        }
        value = value * 10 + (c - '0');
      }
      return value;
    }

    /**
     * Reads a pointer's one-letter part-of-speech code.
     *
     * @return One of {@code n}, {@code v}, {@code a}, {@code r}.
     * @throws InvalidFormatException Thrown if the code is not one of those letters.
     */
    private char nextPointerPos() throws InvalidFormatException {
      final String pos = next("pointer pos");
      if (pos.length() == 1) {
        final char c = pos.charAt(0);
        if (c == 'n' || c == 'v' || c == 'a' || c == 'r') {
          return c;
        }
      }
      throw malformed("Pointer pos must be one of n, v, a, r, got: " + pos);
    }

    /**
     * Reads a non-negative decimal field of ASCII digits.
     *
     * @param field The field name used when parsing fails.
     * @param label The field label used for a negative value.
     * @return The parsed value.
     * @throws InvalidFormatException Thrown if the field is missing, invalid, or negative.
     */
    private int nextNonNegativeInt(String field, String label) throws InvalidFormatException {
      final String token = next(field);
      if (token.charAt(0) == '-') {
        throw malformed(label + " must not be negative, got: " + token);
      }
      int value = 0;
      for (int i = 0; i < token.length(); i++) {
        final char c = token.charAt(i);
        final int digit = c - '0';
        if (!StringUtil.isAsciiDigit(c) || value > (Integer.MAX_VALUE - digit) / 10) {
          throw malformed(field + " is not an unsigned decimal integer: " + token);
        }
        value = value * 10 + digit;
      }
      return value;
    }

    /**
     * Reads a fixed-width integer of ASCII digits, with {@code a} to {@code f} in either case
     * for base 16.
     *
     * @param field The field name used when parsing fails.
     * @param radix The numeric radix, either 10 or 16.
     * @param width The required field width.
     * @return The parsed value.
     * @throws InvalidFormatException Thrown if the field has the wrong width or contains a digit
     *     outside the radix.
     */
    private int nextFixedInt(String field, int radix, int width) throws InvalidFormatException {
      return parseFixedInt(field, radix, width, next(field));
    }

    /**
     * Reads a non-negative fixed-width count.
     *
     * @param field The field name used when parsing fails.
     * @param radix The numeric radix.
     * @param width The required field width.
     * @param label The field label used for a negative value.
     * @return The parsed count.
     * @throws InvalidFormatException Thrown if the field is negative or malformed.
     */
    private int nextFixedCount(String field, int radix, int width, String label)
        throws InvalidFormatException {
      final String token = next(field);
      if (token.charAt(0) == '-') {
        throw malformed(label + " must not be negative, got: " + token);
      }
      return parseFixedInt(field, radix, width, token);
    }

    /**
     * Parses a fixed-width integer already read from the line.
     *
     * @param field The field name used when parsing fails.
     * @param radix The numeric radix, either 10 or 16.
     * @param width The required field width.
     * @param token The field value.
     * @return The parsed value.
     * @throws InvalidFormatException Thrown if the field has the wrong width or contains a digit
     *     outside the radix.
     */
    private int parseFixedInt(String field, int radix, int width, String token)
        throws InvalidFormatException {
      if (token.length() != width) {
        throw malformed(fixedIntegerMessage(field, radix, width, token));
      }
      int value = 0;
      for (int i = 0; i < token.length(); i++) {
        final char c = token.charAt(i);
        final int digit;
        if (StringUtil.isAsciiDigit(c)) {
          digit = c - '0';
        } else if (c >= 'a' && c <= 'f') {
          digit = c - 'a' + 10;
        } else if (c >= 'A' && c <= 'F') {
          digit = c - 'A' + 10;
        } else {
          throw malformed(fixedIntegerMessage(field, radix, width, token));
        }
        if (digit >= radix) {
          throw malformed(fixedIntegerMessage(field, radix, width, token));
        }
        value = value * radix + digit;
      }
      return value;
    }

    /**
     * Builds the fixed-width integer error detail.
     *
     * @param field The field name.
     * @param radix The numeric radix.
     * @param width The required field width.
     * @param token The rejected field value.
     * @return The message detail.
     */
    private String fixedIntegerMessage(String field, int radix, int width, String token) {
      return field + " must be a " + width + "-digit base-" + radix
          + " integer, got: " + token;
    }

    /**
     * Counts the space-prefixed fields of a width that still fit in the line.
     *
     * @param width The field width.
     * @return The maximum number of such fields after the current position.
     */
    private int remainingFixedWidthFields(int width) {
      return (line.length() - position) / (width + 1);
    }

    /**
     * Rejects fields after a complete index entry.
     *
     * @param parsedFields The fields already consumed.
     * @throws InvalidFormatException Thrown if another field remains.
     */
    private void requireEnd(String parsedFields) throws InvalidFormatException {
      skipSeparators();
      if (position < line.length()) {
        throw malformed("Unexpected field after " + parsedFields + ": " + next("field"));
      }
    }

    /**
     * Reads the gloss: the remainder after the pipe separator, without the surrounding spaces.
     *
     * @return The gloss text.
     * @throws InvalidFormatException Thrown if the pipe separator is missing.
     */
    private String gloss() throws InvalidFormatException {
      final String separator = next("gloss separator");
      if (!"|".equals(separator)) {
        throw malformed("Expected the | gloss separator, got: " + separator);
      }
      skipSeparators();
      int end = line.length();
      while (end > position && line.charAt(end - 1) == FIELD_SEPARATOR) {
        end--;
      }
      return line.substring(position, end);
    }

    /**
     * Builds a malformed-file exception at this tokenizer's line.
     *
     * @param message The failure detail.
     * @return The exception to throw.
     */
    private InvalidFormatException malformed(String message) {
      return WndbReader.this.malformed(fileName, lineNumber, message);
    }
  }

  /** A parsed pointer, kept until the target synset is known. */
  private record RawPointer(WordNetRelation relation, String targetId, int targetWord,
                            int lineNumber) {
  }

  /** A parsed data-file synset, kept until its pointer targets can be resolved. */
  private static final class RawSynset {
    private final String id;
    private final WordNetPOS pos;
    private final List<String> lemmas;
    private final String gloss;
    private final List<RawPointer> pointers;
    private final String fileName;

    /**
     * Creates a raw synset gathered while parsing a data file.
     *
     * @param id         The synset id.
     * @param pos        The part of speech.
     * @param lemmas     The member lemmas.
     * @param gloss      The gloss text.
     * @param pointers   The raw pointers to resolve.
     * @param fileName   The source file name.
     */
    private RawSynset(String id, WordNetPOS pos, List<String> lemmas, String gloss,
                      List<RawPointer> pointers, String fileName) {
      this.id = id;
      this.pos = pos;
      this.lemmas = lemmas;
      this.gloss = gloss;
      this.pointers = pointers;
      this.fileName = fileName;
    }

    /**
     * Tests whether this synset lists a lemma.
     *
     * @param foldedLemma The lemma, folded with {@link LemmaFolding#fold(String)}.
     * @return {@code true} if one of the synset's words folds to {@code foldedLemma}.
     */
    private boolean lists(String foldedLemma) {
      for (final String lemma : lemmas) {
        if (foldedLemma.equals(LemmaFolding.fold(lemma))) {
          return true;
        }
      }
      return false;
    }
  }

  /**
   * Builds the WNDB pointer-symbol to {@link WordNetRelation} table.
   *
   * @return The immutable symbol table.
   */
  private static Map<String, WordNetRelation> pointerSymbols() {
    final Map<String, WordNetRelation> symbols = new HashMap<>();
    symbols.put("!", WordNetRelation.ANTONYM);
    symbols.put("@", WordNetRelation.HYPERNYM);
    symbols.put("@i", WordNetRelation.INSTANCE_HYPERNYM);
    symbols.put("~", WordNetRelation.HYPONYM);
    symbols.put("~i", WordNetRelation.INSTANCE_HYPONYM);
    symbols.put("#m", WordNetRelation.MEMBER_HOLONYM);
    symbols.put("#s", WordNetRelation.SUBSTANCE_HOLONYM);
    symbols.put("#p", WordNetRelation.PART_HOLONYM);
    symbols.put("%m", WordNetRelation.MEMBER_MERONYM);
    symbols.put("%s", WordNetRelation.SUBSTANCE_MERONYM);
    symbols.put("%p", WordNetRelation.PART_MERONYM);
    symbols.put("=", WordNetRelation.ATTRIBUTE);
    symbols.put("+", WordNetRelation.DERIVATIONALLY_RELATED);
    symbols.put("*", WordNetRelation.ENTAILMENT);
    symbols.put(">", WordNetRelation.CAUSE);
    symbols.put("^", WordNetRelation.ALSO_SEE);
    symbols.put("$", WordNetRelation.VERB_GROUP);
    symbols.put("&", WordNetRelation.SIMILAR_TO);
    symbols.put("<", WordNetRelation.PARTICIPLE);
    symbols.put("\\", WordNetRelation.PERTAINYM);
    symbols.put(";c", WordNetRelation.DOMAIN_TOPIC);
    symbols.put("-c", WordNetRelation.MEMBER_OF_DOMAIN_TOPIC);
    symbols.put(";r", WordNetRelation.DOMAIN_REGION);
    symbols.put("-r", WordNetRelation.MEMBER_OF_DOMAIN_REGION);
    symbols.put(";u", WordNetRelation.DOMAIN_USAGE);
    symbols.put("-u", WordNetRelation.MEMBER_OF_DOMAIN_USAGE);
    return Map.copyOf(symbols);
  }
}
