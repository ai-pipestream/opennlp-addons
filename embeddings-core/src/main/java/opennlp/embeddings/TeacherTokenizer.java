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
package opennlp.embeddings;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * The tokenizer side of a teacher model, distilled the way
 * <a href="https://github.com/MinishLab/model2vec">Model2Vec</a> distills it. The class reads
 * the teacher's {@code tokenizer.json} (and, when present, its {@code tokenizer_config.json} for
 * the pad token), decides which vocabulary rows survive into the static table, and rewrites the
 * {@code tokenizer.json} so it describes the distilled table.
 *
 * <p>The cleaning mirrors Model2Vec: tokens matching {@code \[unused\d+\]} are removed, the
 * added-token overlay is pruned to the unknown and pad tokens (the only special tokens a distilled
 * table keeps), the post-processor is dropped (a static table is pooled from content pieces, never
 * wrapped in {@code [CLS]}/{@code [SEP]}), and the surviving tokens keep their original id order
 * but are renumbered to a gapless id space. That new order is the matrix row order.</p>
 *
 * <p>For the forward pass the class reports, per surviving token, its id in the <i>teacher's</i>
 * id space plus the teacher's begin/end-of-sequence wrapper ids: Model2Vec feeds each vocabulary
 * token to the teacher as {@code [bos, token, eos]} and mean-pools the hidden states.</p>
 *
 * <p>The rewrite copies every field it does not change, including the normalizer,
 * pre-tokenizer, and Unigram scores. The cleaned {@code tokenizer.json} continues to describe the
 * distilled table.</p>
 */
final class TeacherTokenizer {

  private static final String TRAILING_CONTENT = "Trailing content after the top-level object";

  /** The prefix of the BERT-style placeholder tokens Model2Vec's cleaning drops. */
  private static final String UNUSED_TOKEN_PREFIX = "[unused";

  /** Marks a template item as the sequence placeholder rather than a special token. */
  private static final String SEQUENCE_PLACEHOLDER_PREFIX = "$";

  /** The WordPiece {@code model.type} of a BERT-family teacher. */
  static final String WORDPIECE = "WordPiece";

  /** The Unigram {@code model.type} of a SentencePiece-family teacher. */
  static final String UNIGRAM = "Unigram";

  private final String json;
  private final String inputName;
  private final String modelType;
  private final List<String> tokensByOriginalId;
  private final int[] keptOriginalIds;
  private final int originalUnkId;
  private final String unkToken;
  private final String padToken;
  private final int padTokenId;
  private final int[] bosIds;
  private final int[] eosIds;
  private final Map<String, Integer> idByOriginalToken;
  private final Boolean lowerCase;

  /** Holds the parsed state; built by {@link #read(Path, Path)}. */
  private TeacherTokenizer(String json, String inputName, String modelType,
                           List<String> tokensByOriginalId,
                           Map<String, Integer> idByOriginalToken, int[] keptOriginalIds,
                           int originalUnkId, String unkToken, String padToken, int padTokenId,
                           int[] bosIds, int[] eosIds, Boolean lowerCase) {
    this.json = json;
    this.inputName = inputName;
    this.modelType = modelType;
    this.tokensByOriginalId = tokensByOriginalId;
    this.idByOriginalToken = idByOriginalToken;
    this.keptOriginalIds = keptOriginalIds;
    this.originalUnkId = originalUnkId;
    this.unkToken = unkToken;
    this.padToken = padToken;
    this.padTokenId = padTokenId;
    this.bosIds = bosIds;
    this.eosIds = eosIds;
    this.lowerCase = lowerCase;
  }

  /**
   * Reads a teacher's tokenizer configuration.
   *
   * @param tokenizerJsonFile   The teacher's {@code tokenizer.json}. Must not be {@code null}
   *                            and must exist.
   * @param tokenizerConfigFile The teacher's {@code tokenizer_config.json}, consulted for the
   *                            pad token only; may be {@code null} (no pad token then).
   * @return The parsed teacher tokenizer.
   * @throws IllegalArgumentException Thrown if {@code tokenizerJsonFile} is {@code null} or
   *     missing.
   * @throws InvalidFormatException Thrown if a file is malformed, the tokenizer model is
   *     neither WordPiece nor Unigram, the vocabulary ids are not a gapless range, the unknown
   *     token is missing, a vocabulary token appears more than once, or the post-processor is
   *     of an unsupported type.
   * @throws IOException Thrown if reading a file fails.
   */
  static TeacherTokenizer read(Path tokenizerJsonFile, Path tokenizerConfigFile)
      throws IOException {
    ParamChecks.requireNonNullArg(tokenizerJsonFile, "tokenizerJsonFile");
    if (!Files.isRegularFile(tokenizerJsonFile)) {
      throw new IllegalArgumentException("File does not exist or is not a regular file: "
          + tokenizerJsonFile);
    }
    final String padToken = tokenizerConfigFile != null && Files.isRegularFile(tokenizerConfigFile)
        ? FlatJsonFields.topLevelString(tokenizerConfigFile, "pad_token") : null;
    final String json = Files.readString(tokenizerJsonFile);
    final String inputName = tokenizerJsonFile.getFileName().toString();
    final JsonCursor cursor = new JsonCursor(json, inputName);
    final JsonReader reader = new JsonReader(cursor);
    cursor.skipWhitespace();
    String modelType = null;
    List<String> tokensById = null;
    String unkToken = null;
    Long unkId = null;
    Boolean lowerCase = null;
    Set<String> addedContents = Set.of();
    PostProcessor postProcessor = new PostProcessor(List.of(), List.of(), null, null, Map.of());
    boolean seenModel = false;
    boolean seenAddedTokens = false;
    boolean seenPostProcessor = false;
    boolean seenNormalizer = false;
    for (String key = cursor.firstKey(); key != null; key = cursor.nextKey("after a field")) {
      switch (key) {
        case "model" -> {
          if (seenModel) {
            throw cursor.malformed("Field 'model' appears more than once");
          }
          seenModel = true;
          final ModelSection model = reader.parseModel();
          modelType = model.type();
          tokensById = model.tokensById();
          unkToken = model.unkToken();
          unkId = model.unkId();
        }
        case "added_tokens" -> {
          if (seenAddedTokens) {
            throw cursor.malformed("Field 'added_tokens' appears more than once");
          }
          seenAddedTokens = true;
          addedContents = reader.parseAddedTokenContents();
        }
        case "post_processor" -> {
          if (seenPostProcessor) {
            throw cursor.malformed("Field 'post_processor' appears more than once");
          }
          seenPostProcessor = true;
          postProcessor = reader.parsePostProcessor();
        }
        case "normalizer" -> {
          if (seenNormalizer) {
            throw cursor.malformed("Field 'normalizer' appears more than once");
          }
          seenNormalizer = true;
          lowerCase = reader.parseNormalizerLowercase();
        }
        default -> cursor.skipValue();
      }
    }
    cursor.requireEnd(TRAILING_CONTENT);
    if (modelType == null || tokensById == null) {
      throw new InvalidFormatException(tokenizerJsonFile + " has no model with a vocabulary; "
          + "it does not look like a teacher's tokenizer.json");
    }
    if (!WORDPIECE.equals(modelType) && !UNIGRAM.equals(modelType)) {
      throw new InvalidFormatException(tokenizerJsonFile + " has a '" + modelType
          + "' tokenizer model; only " + WORDPIECE + " and " + UNIGRAM
          + " teachers are supported");
    }
    final Map<String, Integer> idByToken = new HashMap<>(tokensById.size() * 2);
    for (int id = 0; id < tokensById.size(); id++) {
      final String token = tokensById.get(id);
      final Integer previousId = idByToken.putIfAbsent(token, id);
      if (previousId != null) {
        throw new InvalidFormatException("Vocabulary " + tokenizerJsonFile + " declares token '"
            + token + "' more than once, at ids " + previousId + " and " + id);
      }
    }
    if (unkToken == null) {
      if (unkId == null || unkId < 0 || unkId >= tokensById.size()) {
        throw new InvalidFormatException(tokenizerJsonFile + " does not name an unknown token "
            + "(no model.unk_token / model.unk_id); a distilled table needs one");
      }
      unkToken = tokensById.get(unkId.intValue());
    }
    final Integer originalUnkId = idByToken.get(unkToken);
    if (originalUnkId == null) {
      throw new InvalidFormatException(tokenizerJsonFile + " names the unknown token '"
          + unkToken + "' but it is not in the vocabulary");
    }
    // The wrapper ids come from the cls/sep pairs of a BertProcessing/RobertaProcessing
    // post-processor, or from resolving a TemplateProcessing's special token names through its
    // special_tokens table, falling back to the vocabulary.
    final int[] bosIds = postProcessor.clsId() != null
        ? new int[] {checkedTokenId(postProcessor.clsId(), "cls", tokenizerJsonFile)}
        : resolveNames(postProcessor.bosNames(), postProcessor.specialTokenIds(), idByToken,
            tokenizerJsonFile);
    final int[] eosIds = postProcessor.sepId() != null
        ? new int[] {checkedTokenId(postProcessor.sepId(), "sep", tokenizerJsonFile)}
        : resolveNames(postProcessor.eosNames(), postProcessor.specialTokenIds(), idByToken,
            tokenizerJsonFile);
    final Integer padId = padToken == null ? null : idByToken.get(padToken);
    final int padTokenId = padId == null ? 0 : padId;
    final Set<String> keepSpecial = new HashSet<>();
    keepSpecial.add(unkToken);
    if (padToken != null) {
      keepSpecial.add(padToken);
    }
    final List<Integer> kept = new ArrayList<>(tokensById.size());
    for (int id = 0; id < tokensById.size(); id++) {
      final String token = tokensById.get(id);
      if (isUnusedToken(token) && !keepSpecial.contains(token)) {
        continue;
      }
      if (addedContents.contains(token) && !keepSpecial.contains(token)) {
        continue;
      }
      kept.add(id);
    }
    return new TeacherTokenizer(json, inputName, modelType, tokensById, idByToken,
        kept.stream().mapToInt(Integer::intValue).toArray(), originalUnkId, unkToken, padToken,
        padTokenId, bosIds, eosIds, lowerCase);
  }

  /**
   * {@return whether a token starts with a BERT-style unused placeholder, {@code [unused}
   * followed by at least one decimal digit and {@code ]}}
   *
   * <p>Model2Vec's cleaning drops these tokens by a prefix match of the Python pattern
   * {@code \[unused\d+\]}, so a longer token starting with the placeholder form is dropped the
   * same way, and a digit is any Unicode decimal digit (general category Nd), as Python's
   * {@code \d} is.</p>
   *
   * @param token The vocabulary token.
   */
  private static boolean isUnusedToken(String token) {
    if (!token.startsWith(UNUSED_TOKEN_PREFIX)) {
      return false;
    }
    int i = UNUSED_TOKEN_PREFIX.length();
    final int digitsStart = i;
    while (i < token.length() && Character.isDigit(token.codePointAt(i))) {
      i += Character.charCount(token.codePointAt(i));
    }
    return i > digitsStart && i < token.length() && token.charAt(i) == ']';
  }

  /**
   * {@return the ids the named special tokens resolve to, through the post-processor's
   * special-token table first and the vocabulary second}
   *
   * @param names           The special token names in order.
   * @param specialTokenIds The post-processor's name-to-id table.
   * @param idByToken       The vocabulary, token to id.
   * @param file            The source file, for error messages.
   * @throws InvalidFormatException Thrown if a name has no token id.
   */
  private static int[] resolveNames(List<String> names, Map<String, Long> specialTokenIds,
                                    Map<String, Integer> idByToken, Path file)
      throws InvalidFormatException {
    final int[] ids = new int[names.size()];
    for (int i = 0; i < names.size(); i++) {
      final Long specialId = specialTokenIds.get(names.get(i));
      final Integer vocabId = idByToken.get(names.get(i));
      if (specialId != null) {
        ids[i] = checkedTokenId(specialId, names.get(i), file);
      } else if (vocabId != null) {
        ids[i] = vocabId;
      } else {
        throw new InvalidFormatException(file + " wraps sequences in the special token '"
            + names.get(i) + "' but neither the post-processor nor the vocabulary defines it");
      }
    }
    return ids;
  }

  /**
   * Converts a post-processor token id to the integer representation used by the tokenizer.
   *
   * @param id          The parsed token id.
   * @param description The field or token name that supplied the id.
   * @param file        The source file, for error messages.
   * @return The token id as an integer.
   * @throws InvalidFormatException Thrown if the id is negative or exceeds the integer range.
   */
  private static int checkedTokenId(long id, String description, Path file)
      throws InvalidFormatException {
    if (id < 0 || id > Integer.MAX_VALUE) {
      throw new InvalidFormatException(file + " assigns " + description + " token id " + id
          + " outside the supported integer range");
    }
    return (int) id;
  }

  /** {@return the tokenizer family, {@code "WordPiece"} or {@code "Unigram"}} */
  String modelType() {
    return modelType;
  }

  /** {@return the number of surviving tokens, the matrix row count} */
  int vocabularySize() {
    return keptOriginalIds.length;
  }

  /** {@return the surviving tokens' ids in the teacher's id space, in matrix row order} */
  int[] keptOriginalIds() {
    return keptOriginalIds.clone();
  }

  /** {@return the teacher's pad token id, used to pad batches; 0 when the teacher names none} */
  int padTokenId() {
    return padTokenId;
  }

  /** {@return the unknown token's string} */
  String unkToken() {
    return unkToken;
  }

  /** {@return the pad token's string, or {@code null} when the teacher names none} */
  String padToken() {
    return padToken;
  }

  /**
   * The teacher input sequence for one matrix row: the begin-of-sequence ids, the token's
   * original id, and the end-of-sequence ids.
   *
   * @param row The matrix row.
   * @return The teacher input ids.
   */
  long[] inputSequence(int row) {
    final long[] sequence = new long[bosIds.length + 1 + eosIds.length];
    int i = 0;
    for (final int id : bosIds) {
      sequence[i++] = id;
    }
    sequence[i++] = keptOriginalIds[row];
    for (final int id : eosIds) {
      sequence[i++] = id;
    }
    return sequence;
  }

  /**
   * The teacher input sequence of a segmented term: the begin-of-sequence ids, each piece's
   * original id (the unknown token's id for a piece the vocabulary does not carry), and the
   * end-of-sequence ids.
   *
   * @param pieces The term's piece strings, as the teacher's own segmenter produced them. Must
   *               not be {@code null}.
   * @return The teacher input ids.
   * @throws IllegalArgumentException Thrown if {@code pieces} or one of its elements is
   *     {@code null}.
   */
  long[] inputSequence(List<String> pieces) {
    ParamChecks.requireNonNullArg(pieces, "pieces");
    final long[] sequence = new long[bosIds.length + pieces.size() + eosIds.length];
    int i = 0;
    for (final int id : bosIds) {
      sequence[i++] = id;
    }
    for (int pieceIndex = 0; pieceIndex < pieces.size(); pieceIndex++) {
      final String piece = pieces.get(pieceIndex);
      if (piece == null) {
        throw new IllegalArgumentException("pieces[" + pieceIndex + "] must not be null");
      }
      final Integer id = idByOriginalToken.get(piece);
      sequence[i++] = id == null ? originalUnkId : id;
    }
    for (final int id : eosIds) {
      sequence[i++] = id;
    }
    return sequence;
  }

  /**
   * Looks up the token string of a matrix row.
   *
   * @param row The matrix row, within {@code [0, vocabularySize())}.
   * @return The surviving token at that row.
   */
  String rowToken(int row) {
    return tokensByOriginalId.get(keptOriginalIds[row]);
  }

  /** {@return the whole vocabulary in the teacher's id order, for an id-is-index segmenter} */
  List<String> tokensByOriginalId() {
    return Collections.unmodifiableList(tokensByOriginalId);
  }

  /**
   * {@return the {@code normalizer.lowercase} flag of the teacher's {@code tokenizer.json}, or
   * {@code null} when the tokenizer does not state it}
   */
  Boolean lowerCase() {
    return lowerCase;
  }

  /**
   * Writes the cleaned {@code tokenizer.json}: the surviving vocabulary renumbered, the
   * added-token overlay pruned to the unknown and pad tokens, the post-processor nulled, and
   * every other field copied byte for byte from the teacher's file.
   *
   * @param file The file to write. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code file} is {@code null}.
   * @throws IOException Thrown if writing fails.
   */
  void writeCleaned(Path file) throws IOException {
    ParamChecks.requireNonNullArg(file, "file");
    final Map<Integer, Integer> newIdByOriginal = new HashMap<>(keptOriginalIds.length * 2);
    for (int row = 0; row < keptOriginalIds.length; row++) {
      newIdByOriginal.put(keptOriginalIds[row], row);
    }
    final JsonCursor cursor = new JsonCursor(json, inputName);
    final StringBuilder out = new StringBuilder(json.length());
    cursor.skipWhitespace();
    out.append('{');
    boolean first = true;
    for (String key = cursor.firstKey(); key != null; key = cursor.nextKey("after a field")) {
      if (!first) {
        out.append(',');
      }
      first = false;
      out.append(cursor.rawKey()).append(':');
      switch (key) {
        case "model" -> rewriteModel(cursor, out, newIdByOriginal);
        case "added_tokens" -> {
          cursor.skipValue();
          out.append(rewrittenAddedTokens(newIdByOriginal));
        }
        case "post_processor" -> {
          cursor.skipValue();
          out.append("null");
        }
        default -> out.append(copyRawValue(cursor));
      }
    }
    cursor.requireEnd(TRAILING_CONTENT);
    out.append('}');
    Files.writeString(file, out.toString());
  }

  /**
   * Rewrites the {@code model} object: the vocabulary renumbered to the surviving rows, the
   * Unigram {@code unk_id} remapped, every other field copied byte for byte.
   *
   * @param cursor          The cursor, positioned at the object's opening brace.
   * @param out             The output accumulator.
   * @param newIdByOriginal The original-to-new id map.
   */
  private void rewriteModel(JsonCursor cursor, StringBuilder out,
                            Map<Integer, Integer> newIdByOriginal)
      throws InvalidFormatException {
    out.append('{');
    boolean first = true;
    for (String key = cursor.firstKey(); key != null; key = cursor.nextKey("after a model field")) {
      if (!first) {
        out.append(',');
      }
      first = false;
      out.append(cursor.rawKey()).append(':');
      switch (key) {
        case "vocab" -> out.append(rewrittenVocab(cursor, newIdByOriginal));
        case "unk_id" -> {
          cursor.skipValue();
          out.append(newIdByOriginal.getOrDefault(originalUnkId, 0));
        }
        default -> out.append(copyRawValue(cursor));
      }
    }
    out.append('}');
  }

  /**
   * {@return the rewritten vocabulary value: for a WordPiece dictionary the kept entries with
   * their new ids (raw key spans reused), for a Unigram list the kept {@code [piece, score]}
   * entries byte for byte}
   *
   * @param cursor          The cursor, positioned at the vocabulary's opening character.
   * @param newIdByOriginal The original-to-new id map.
   */
  private String rewrittenVocab(JsonCursor cursor, Map<Integer, Integer> newIdByOriginal)
      throws InvalidFormatException {
    final StringBuilder out = new StringBuilder();
    boolean first = true;
    if (cursor.peek() == '{') {
      out.append('{');
      for (String key = cursor.firstKey(); key != null;
           key = cursor.nextKey("after a vocab entry")) {
        final long originalId = cursor.parseLong();
        final Integer row = newIdByOriginal.get((int) originalId);
        if (row != null) {
          if (!first) {
            out.append(',');
          }
          first = false;
          out.append(cursor.rawKey()).append(':').append(row);
        }
      }
      out.append('}');
    } else {
      out.append('[');
      int originalId = 0;
      for (boolean more = cursor.firstElement(); more;
           more = cursor.nextElement("after a vocab entry")) {
        final int entryStart = cursor.position();
        cursor.expect('[');
        cursor.skipWhitespace();
        cursor.parseString();
        cursor.skipWhitespace();
        cursor.expect(',');
        cursor.skipWhitespace();
        cursor.skipValue();
        cursor.skipWhitespace();
        cursor.expect(']');
        if (newIdByOriginal.containsKey(originalId++)) {
          if (!first) {
            out.append(',');
          }
          first = false;
          out.append(json, entryStart, cursor.position());
        }
      }
      out.append(']');
    }
    return out.toString();
  }

  /**
   * {@return the pruned {@code added_tokens} value: the unknown and pad tokens at their new ids,
   * with the flag convention Model2Vec writes (the pad token strips around itself, the unknown
   * token does not)}
   *
   * @param newIdByOriginal The original-to-new id map.
   */
  private String rewrittenAddedTokens(Map<Integer, Integer> newIdByOriginal) {
    record Added(int id, String content, boolean pad) {
    }
    final List<Added> kept = new ArrayList<>(2);
    for (int id = 0; id < tokensByOriginalId.size(); id++) {
      final String token = tokensByOriginalId.get(id);
      final Integer row = newIdByOriginal.get(id);
      if (row == null) {
        continue;
      }
      if (token.equals(unkToken)) {
        kept.add(new Added(row, token, false));
      } else if (token.equals(padToken)) {
        kept.add(new Added(row, token, true));
      }
    }
    kept.sort(Comparator.comparingInt(Added::id));
    final StringBuilder out = new StringBuilder("[");
    boolean first = true;
    for (final Added added : kept) {
      if (!first) {
        out.append(',');
      }
      first = false;
      out.append("{\"id\":").append(added.id())
          .append(",\"content\":").append(JsonStrings.quote(added.content()))
          .append(",\"single_word\":").append(added.pad())
          .append(",\"lstrip\":").append(added.pad())
          .append(",\"rstrip\":").append(added.pad())
          .append(",\"normalized\":").append(added.pad())
          .append(",\"special\":true}");
    }
    return out.append(']').toString();
  }

  /**
   * {@return the raw text of the JSON value at the cursor, unchanged}
   *
   * @param cursor The cursor, positioned at the value.
   */
  private String copyRawValue(JsonCursor cursor) throws InvalidFormatException {
    final int start = cursor.position();
    cursor.skipValue();
    return json.substring(start, cursor.position());
  }

  /** The fields read out of the {@code model} object. */
  private record ModelSection(String type, List<String> tokensById, String unkToken, Long unkId) {
  }

  /** The wrapper names or ids of a post-processor, plus its special-token id table. */
  private record PostProcessor(List<String> bosNames, List<String> eosNames, Long clsId,
                               Long sepId, Map<String, Long> specialTokenIds) {
  }

  /**
   * Reads the parts of a {@code tokenizer.json} under one cursor, the state every method shares.
   * Each method reads the value that starts at the cursor. The model assembler reads the
   * normalizer flag with it too.
   */
  static final class JsonReader {

    private final JsonCursor cursor;

    /**
     * Creates a reader over a cursor.
     *
     * @param cursor The cursor to read from.
     */
    JsonReader(JsonCursor cursor) {
      this.cursor = cursor;
    }

    /**
     * Reads the flat {@code lowercase} boolean of a {@code normalizer} object, for the BERT
     * normalizer a WordPiece tokenizer carries. Shared with {@link ModelAssembler}, which derives
     * a distilled directory's {@code do_lower_case} from the same flag.
     *
     * @return The {@code lowercase} flag, or {@code null} when the value is JSON null or the flag
     *     is absent (for example a nested normalizer with no flat flag).
     * @throws InvalidFormatException Thrown if the normalizer object is malformed.
     */
    Boolean parseNormalizerLowercase() throws InvalidFormatException {
      if (cursor.peek() != '{') {
        cursor.skipValue();
        return null;
      }
      Boolean lowerCase = null;
      boolean seenLowerCase = false;
      for (String key = cursor.firstKey(); key != null;
           key = cursor.nextKey("after a normalizer field")) {
        if ("lowercase".equals(key)) {
          if (seenLowerCase) {
            throw cursor.malformed("Field 'normalizer.lowercase' appears more than once");
          }
          seenLowerCase = true;
          if (cursor.consumeLiteral("true")) {
            lowerCase = Boolean.TRUE;
          } else if (cursor.consumeLiteral("false")) {
            lowerCase = Boolean.FALSE;
          } else {
            throw cursor.malformed("Field 'normalizer.lowercase' must be a boolean");
          }
        } else {
          cursor.skipValue();
        }
      }
      return lowerCase;
    }

    /**
     * Parses the {@code model} object for its type, its vocabulary in id order, and its unknown
     * token (by name for WordPiece, by id for Unigram).
     *
     * @return The parsed section.
     */
    private ModelSection parseModel() throws InvalidFormatException {
      String type = null;
      List<String> tokensById = null;
      String unkToken = null;
      Long unkId = null;
      boolean seenType = false;
      boolean seenUnkToken = false;
      boolean seenUnkId = false;
      boolean seenVocabulary = false;
      for (String key = cursor.firstKey(); key != null; key = cursor.nextKey("after a model field")) {
        switch (key) {
          case "type" -> {
            if (seenType) {
              throw cursor.malformed("Field 'model.type' appears more than once");
            }
            seenType = true;
            type = cursor.parseString();
          }
          case "unk_token" -> {
            if (seenUnkToken) {
              throw cursor.malformed("Field 'model.unk_token' appears more than once");
            }
            seenUnkToken = true;
            unkToken = cursor.parseString();
          }
          case "unk_id" -> {
            if (seenUnkId) {
              throw cursor.malformed("Field 'model.unk_id' appears more than once");
            }
            seenUnkId = true;
            if (!cursor.consumeLiteral("null")) {
              unkId = cursor.parseLong();
            }
          }
          case "vocab" -> {
            if (seenVocabulary) {
              throw cursor.malformed("Field 'model.vocab' appears more than once");
            }
            seenVocabulary = true;
            tokensById = parseVocab();
          }
          default -> cursor.skipValue();
        }
      }
      return new ModelSection(type, tokensById, unkToken, unkId);
    }

    /**
     * {@return the vocabulary in id order, either from a WordPiece {@code "token": id} dictionary
     * or from a Unigram {@code [piece, score]} list; dictionary ids must form a gapless range}
     *
     */
    private List<String> parseVocab() throws InvalidFormatException {
      if (cursor.peek() == '{') {
        final Map<Long, String> tokenById = new HashMap<>();
        for (String token = cursor.firstKey(); token != null;
             token = cursor.nextKey("after a vocab entry")) {
          final long id = cursor.parseLong();
          if (tokenById.putIfAbsent(id, token) != null) {
            throw cursor.malformed("Vocabulary id " + id + " is assigned more than once");
          }
        }
        final List<Map.Entry<Long, String>> entries = new ArrayList<>(tokenById.entrySet());
        entries.sort(Comparator.comparingLong(Map.Entry::getKey));
        final List<String> ordered = new ArrayList<>(entries.size());
        for (int row = 0; row < entries.size(); row++) {
          if (entries.get(row).getKey() != row) {
            throw cursor.malformed("Vocabulary ids are not a gapless range: expected id " + row
                + " but found " + entries.get(row).getKey());
          }
          ordered.add(entries.get(row).getValue());
        }
        return ordered;
      }
      final List<String> pieces = new ArrayList<>();
      for (boolean more = cursor.firstElement(); more;
           more = cursor.nextElement("after a vocab entry")) {
        cursor.expect('[');
        cursor.skipWhitespace();
        pieces.add(cursor.parseString());
        cursor.skipWhitespace();
        cursor.expect(',');
        cursor.skipWhitespace();
        cursor.skipValue();
        cursor.skipWhitespace();
        cursor.expect(']');
      }
      return pieces;
    }

    /**
     * {@return the contents of the {@code added_tokens} overlay}
     *
     */
    private Set<String> parseAddedTokenContents() throws InvalidFormatException {
      final Set<String> contents = new HashSet<>();
      for (boolean more = cursor.firstElement(); more;
           more = cursor.nextElement("after an added token")) {
        String content = null;
        boolean seenContent = false;
        for (String key = cursor.firstKey(); key != null;
             key = cursor.nextKey("after an added token field")) {
          if ("content".equals(key)) {
            if (seenContent) {
              throw cursor.malformed("Field 'added_tokens[].content' appears more than once");
            }
            seenContent = true;
            content = cursor.parseString();
          } else {
            cursor.skipValue();
          }
        }
        if (content != null) {
          contents.add(content);
        }
      }
      return contents;
    }

    /**
     * Parses the {@code post_processor} for the wrapper a single-sequence encoding adds. Supports
     * the {@code TemplateProcessing} form (string or structured template) and the
     * {@code BertProcessing}/{@code RobertaProcessing} forms with their {@code cls}/{@code sep}
     * pairs; a {@code null} post-processor means no wrapper.
     *
     * @return The parsed post-processor.
     * @throws InvalidFormatException Thrown if the type is not one of the supported forms.
     */
    private PostProcessor parsePostProcessor() throws InvalidFormatException {
      if (cursor.consumeLiteral("null")) {
        return new PostProcessor(List.of(), List.of(), null, null, Map.of());
      }
      String type = null;
      List<String> bosNames = List.of();
      List<String> eosNames = List.of();
      Map<String, Long> specialTokenIds = Map.of();
      Long clsId = null;
      Long sepId = null;
      boolean seenType = false;
      boolean seenSingle = false;
      boolean seenSpecialTokens = false;
      boolean seenCls = false;
      boolean seenSep = false;
      for (String key = cursor.firstKey(); key != null;
           key = cursor.nextKey("after a post-processor field")) {
        switch (key) {
          case "type" -> {
            if (seenType) {
              throw cursor.malformed("Field 'post_processor.type' appears more than once");
            }
            seenType = true;
            type = cursor.parseString();
          }
          case "single" -> {
            if (seenSingle) {
              throw cursor.malformed("Field 'post_processor.single' appears more than once");
            }
            seenSingle = true;
            final List<List<String>> wrapper = parseTemplate();
            bosNames = wrapper.get(0);
            eosNames = wrapper.get(1);
          }
          case "special_tokens" -> {
            if (seenSpecialTokens) {
              throw cursor.malformed(
                  "Field 'post_processor.special_tokens' appears more than once");
            }
            seenSpecialTokens = true;
            specialTokenIds = parseSpecialTokenIds();
          }
          case "cls" -> {
            if (seenCls) {
              throw cursor.malformed("Field 'post_processor.cls' appears more than once");
            }
            seenCls = true;
            clsId = parseTokenIdPair();
          }
          case "sep" -> {
            if (seenSep) {
              throw cursor.malformed("Field 'post_processor.sep' appears more than once");
            }
            seenSep = true;
            sepId = parseTokenIdPair();
          }
          default -> cursor.skipValue();
        }
      }
      if (type == null) {
        throw cursor.malformed("post_processor.type is required");
      }
      return switch (type) {
        case "TemplateProcessing" -> {
          if (!seenSingle) {
            throw cursor.malformed("post_processor.single is required for TemplateProcessing");
          }
          yield new PostProcessor(bosNames, eosNames, null, null, specialTokenIds);
        }
        case "BertProcessing", "RobertaProcessing" -> {
          if (clsId == null) {
            throw cursor.malformed("post_processor.cls is required for " + type);
          }
          if (sepId == null) {
            throw cursor.malformed("post_processor.sep is required for " + type);
          }
          yield new PostProcessor(List.of(), List.of(), clsId, sepId, specialTokenIds);
        }
        default -> throw new InvalidFormatException("The post_processor type '" + type
            + "' is not supported; expected TemplateProcessing, BertProcessing, or "
            + "RobertaProcessing");
      };
    }

    /**
     * {@return a two-element list: the special token names before the sequence placeholder (the
     * begin-of-sequence wrapper) and those after it (the end-of-sequence wrapper); the template is
     * either a string like {@code "[CLS] $A [SEP]"} or a list of {@code SpecialToken}/{@code
     * Sequence} items}
     *
     */
    private List<List<String>> parseTemplate() throws InvalidFormatException {
      final List<String> bos = new ArrayList<>(1);
      final List<String> eos = new ArrayList<>(1);
      int sequenceCount = 0;
      if (cursor.peek() == '"') {
        // The template is items separated by whitespace runs, such as "[CLS] $A [SEP]".
        final String template = cursor.parseString();
        List<String> current = bos;
        final int length = template.length();
        int i = 0;
        while (i < length) {
          final int c = template.codePointAt(i);
          if (StringUtil.isUnicodeWhitespace(c)) {
            i += Character.charCount(c);
            continue;
          }
          final int start = i;
          while (i < length && !StringUtil.isUnicodeWhitespace(template.codePointAt(i))) {
            i += Character.charCount(template.codePointAt(i));
          }
          final String part = template.substring(start, i);
          if (part.startsWith(SEQUENCE_PLACEHOLDER_PREFIX)) {
            sequenceCount++;
            current = eos;
          } else {
            current.add(part);
          }
        }
        requireSingleSequence(sequenceCount);
        return List.of(bos, eos);
      }
      List<String> current = bos;
      for (boolean more = cursor.firstElement(); more;
           more = cursor.nextElement("after a template item")) {
        cursor.expect('{');
        cursor.skipWhitespace();
        final String itemType = cursor.parseString();
        cursor.skipWhitespace();
        cursor.expect(':');
        cursor.skipWhitespace();
        String id = null;
        boolean seenId = false;
        for (String key = cursor.firstKey(); key != null;
             key = cursor.nextKey("after a template item field")) {
          if ("id".equals(key)) {
            if (seenId) {
              throw cursor.malformed("Field 'post_processor.single[].id' appears more than once");
            }
            seenId = true;
            id = cursor.parseString();
          } else {
            cursor.skipValue();
          }
        }
        cursor.skipWhitespace();
        cursor.expect('}');
        if ("SpecialToken".equals(itemType)) {
          if (id == null) {
            throw cursor.malformed("SpecialToken template item needs an id");
          }
          current.add(id);
        } else if ("Sequence".equals(itemType)) {
          if (id == null) {
            throw cursor.malformed("Sequence template item needs an id");
          }
          sequenceCount++;
          current = eos;
        } else {
          throw cursor.malformed("Unknown template item type: '" + itemType + "'");
        }
      }
      requireSingleSequence(sequenceCount);
      return List.of(bos, eos);
    }

    /**
     * Verifies that a single-sequence template inserts its input once.
     *
     * @param count  The number of sequence placeholders read.
     * @throws InvalidFormatException Thrown unless {@code count} is one.
     */
    private void requireSingleSequence(int count) throws InvalidFormatException {
      if (count != 1) {
        throw cursor.malformed("A single template needs exactly one sequence placeholder; found "
            + count);
      }
    }

    /**
     * {@return the post-processor's special-token id table, name to the first of its ids}
     *
     */
    private Map<String, Long> parseSpecialTokenIds() throws InvalidFormatException {
      final Map<String, Long> ids = new HashMap<>();
      final Set<String> names = new HashSet<>();
      for (String name = cursor.firstKey(); name != null;
           name = cursor.nextKey("after a special token")) {
        if (!names.add(name)) {
          throw cursor.malformed("Special token '" + name + "' appears more than once");
        }
        Long id = null;
        boolean seenIds = false;
        for (String key = cursor.firstKey(); key != null;
             key = cursor.nextKey("after a special token field")) {
          if ("ids".equals(key)) {
            if (seenIds) {
              throw cursor.malformed("Field 'post_processor.special_tokens."
                  + name + ".ids' appears more than once");
            }
            seenIds = true;
            if (!cursor.firstElement()) {
              throw cursor.malformed("Field 'post_processor.special_tokens." + name
                  + ".ids' is empty");
            }
            id = cursor.parseLong();
            while (cursor.nextElement("after a special token id")) {
              cursor.skipValue();
            }
          } else {
            cursor.skipValue();
          }
        }
        if (id != null) {
          ids.put(name, id);
        }
      }
      return ids;
    }

    /**
     * {@return the id of a {@code ["token", id]} pair, as {@code cls} and {@code sep} carry it}
     *
     */
    private Long parseTokenIdPair() throws InvalidFormatException {
      cursor.expect('[');
      cursor.skipWhitespace();
      cursor.parseString();
      cursor.skipWhitespace();
      cursor.expect(',');
      cursor.skipWhitespace();
      final long id = cursor.parseLong();
      cursor.skipWhitespace();
      cursor.expect(']');
      return id;
    }
  }
}
