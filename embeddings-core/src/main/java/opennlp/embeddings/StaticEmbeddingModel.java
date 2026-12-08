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
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SortedSet;
import java.util.TreeSet;
import java.util.function.IntConsumer;
import java.util.function.IntFunction;
import java.util.function.IntPredicate;

import opennlp.subword.sentencepiece.SentencePieceTokenizer;
import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.tokenize.SubwordPiece;
import opennlp.tools.tokenize.SubwordTokenizer;
import opennlp.tools.tokenize.WordpieceEncoder;
import opennlp.tools.tokenize.WordpieceTokenizer;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.java.Experimental;

/**
 * A static (non-contextual) sentence embedding model: a per-token vector table plus subword
 * tokenization. To embed text, the model retrieves each tokenized piece's row, applies optional
 * weights, mean-pools the rows, and optionally L2-normalizes the result.
 *
 * <p>It loads distilled tables in the
 * <a href="https://github.com/MinishLab/model2vec">Model2Vec</a> release layout for both
 * tokenizer families:
 * WordPiece models carry a {@code vocab.txt} whose line number is the matrix row, and
 * Unigram models carry a {@code tokenizer.json} whose {@code model.vocab} list order is the row
 * order and whose normalizer and scores drive segmentation. Separate-file SentencePiece layouts
 * carry a trained {@code .model} file in addition to the JSON vocabulary. In every layout the
 * {@code model.safetensors} holds one 2-D matrix ({@code F32}, {@code F16}, {@code BF16},
 * {@code F64} or {@code I8}), with an optional per-token {@code weights} tensor and an optional
 * {@code mapping} tensor that points each token at a matrix row when the vocabulary was
 * quantized to fewer rows; the mapped rows are expanded to one row per token at load. Matrix
 * rows are resolved by piece <i>string</i>, never by tokenizer id, so the two files may order or
 * offset their ids differently without corrupting lookups. Loading rejects a poolable piece
 * with no matrix row.</p>
 *
 * <p>Special pieces (the WordPiece {@code [CLS]}, {@code [SEP]}, and {@code [UNK]} tokens, a
 * SentencePiece model's control and unknown pieces) are never pooled; the sum is divided by the
 * count of pooled pieces, not the sum of weights. A text with no in-vocabulary pieces yields a
 * zero vector.</p>
 *
 * <p>Embedding pools at most {@link #maxTokens()} tokens per text, the {@code max_length} of a
 * model directory's {@code config.json} as Model2Vec reads it: 512 when the field is absent,
 * no limit when it is JSON {@code null}. Every token the tokenizer emits counts toward the
 * limit, unknown pieces included although they are not pooled, and a matched term counts as
 * one. The text is first cut to the limit times the median code point length of the
 * vocabulary tokens. The explicit file loaders use the default of 512;
 * {@link #withMaxTokens(int)} gives a model with another limit.</p>
 *
 * <p>A model directory may additionally carry a {@code terms.txt}: whole words and multi-word
 * phrases distilled through the teacher as units, owning the matrix rows after the subword
 * rows. Embedding then matches the text against these terms greedily
 * longest-first, pools a matched term's single row in place of its words' subword pieces, and
 * tokenizes only the text between matches. Without the file, all text uses subword tokenization.
 * Term matching is case-insensitive regardless of the subword tokenizer's casing.</p>
 *
 * <p>Instances are immutable and safe for concurrent use after construction.</p>
 *
 * <p>Warning: Experimental new feature; the API might change in a later release.</p>
 *
 * @since 3.0.0
 */
@Experimental
@ThreadSafe
public final class StaticEmbeddingModel implements TextEmbedder {

  /** How the tokenizer treats letter case, matching the base model's tokenizer configuration. */
  public enum Casing {

    /** Lower-case and strip accents, the uncased BGE/BERT convention. */
    UNCASED,

    /** Preserve case and accents. */
    CASED
  }

  /** Whether pooled vectors are length-normalized, matching the model's configuration. */
  public enum Normalization {

    /** L2-normalize each pooled vector. */
    L2,

    /** Leave pooled vectors unnormalized. */
    NONE
  }

  private static final String WEIGHTS_TENSOR_NAME = "weights";
  // Model2Vec's vocabulary quantization: the matrix row of every token id.
  private static final String MAPPING_TENSOR_NAME = "mapping";
  // The only pooling this model implements; the value the distiller writes into config.json.
  private static final String MEAN_POOLING = "mean";
  // Model2Vec's token limit when config.json has no max_length; a JSON null means no limit.
  private static final int DEFAULT_MAX_TOKENS = 512;
  private static final String MAX_LENGTH_FIELD = "max_length";
  private static final int[] NO_EXCLUDED_ROWS = new int[0];
  // Conventional WordPiece special tokens, excluded from neighbor results when present.
  private static final Set<String> WORDPIECE_SPECIAL_TOKENS =
      Set.of(WordpieceTokenizer.BERT_CLS_TOKEN, WordpieceTokenizer.BERT_SEP_TOKEN,
          WordpieceTokenizer.BERT_UNK_TOKEN, "[PAD]", "[MASK]");
  private static final Set<String> SENTENCEPIECE_SPECIAL_TOKENS =
      Set.of("<s>", "</s>", "<pad>", "<unk>", "<mask>");

  // The table as stored, row-major: one row per model row, or fewer rows when a token
  // mapping names the table row of each model row.
  private final float[] embeddings;
  // The table row of every model row; null when model row i is table row i.
  private final int[] tableRows;
  private final float[] weights;
  private final int dimension;
  private final EmbeddingVocabulary vocabulary;
  private final SubwordTokenizer tokenizer;
  // Tokenizer-id test for pieces that are never pooled (delimiter, control, unknown pieces).
  private final IntPredicate skipPieceId;
  private final boolean normalize;
  // The model rows: the vocabulary rows, then the term rows.
  private final int rowCount;
  // Per-table-row L2 norms and per-model-row special-token mask, precomputed at load time for
  // the neighbor scan.
  private final double[] rowNorms;
  private final boolean[] specialRows;
  // The term rows after the subword rows; empty for a model without a term table.
  private final TermTable terms;
  // The median code point length of the vocabulary tokens, the most tokens pooled per text,
  // and the code points kept before tokenizing.
  private final int medianCodePoints;
  private final int maxTokens;
  private final int maxCodePoints;

  /** Holds the loaded, validated state; callers reach this through the {@code load} factories. */
  private StaticEmbeddingModel(Matrix matrix, EmbeddingVocabulary vocabulary,
                               SubwordTokenizer tokenizer, IntPredicate skipPieceId,
                               boolean normalize, boolean[] specialRows, TermTable terms,
                               int maxTokens) {
    this.embeddings = matrix.embeddings();
    this.tableRows = matrix.tableRows();
    this.weights = matrix.weights();
    this.dimension = matrix.dimension();
    this.vocabulary = vocabulary;
    this.tokenizer = tokenizer;
    this.skipPieceId = skipPieceId;
    this.normalize = normalize;
    this.rowCount = vocabulary.size() + terms.size();
    this.specialRows = specialRows;
    this.terms = terms;
    this.medianCodePoints = medianCodePoints(vocabulary.orderedTokens());
    this.maxTokens = maxTokens;
    this.maxCodePoints = maxCodePoints(medianCodePoints, maxTokens);
    this.rowNorms = rowNorms(embeddings.length / dimension);
  }

  /**
   * Shares the state of a loaded model under another token limit.
   *
   * @param model     The loaded model.
   * @param maxTokens The token limit.
   */
  private StaticEmbeddingModel(StaticEmbeddingModel model, int maxTokens) {
    this.embeddings = model.embeddings;
    this.tableRows = model.tableRows;
    this.weights = model.weights;
    this.dimension = model.dimension;
    this.vocabulary = model.vocabulary;
    this.tokenizer = model.tokenizer;
    this.skipPieceId = model.skipPieceId;
    this.normalize = model.normalize;
    this.rowCount = model.rowCount;
    this.specialRows = model.specialRows;
    this.terms = model.terms;
    this.medianCodePoints = model.medianCodePoints;
    this.maxTokens = maxTokens;
    this.maxCodePoints = maxCodePoints(medianCodePoints, maxTokens);
    this.rowNorms = model.rowNorms;
  }

  /**
   * {@return the median code point length of the vocabulary tokens, rounded down, as Model2Vec
   * computes it: for an even count the mean of the two middle lengths; {@code -1} for an empty
   * vocabulary}
   *
   * @param tokens The vocabulary tokens.
   */
  private static int medianCodePoints(List<String> tokens) {
    if (tokens.isEmpty()) {
      return -1;
    }
    final int[] lengths = new int[tokens.size()];
    for (int i = 0; i < lengths.length; i++) {
      final String token = tokens.get(i);
      lengths[i] = token.codePointCount(0, token.length());
    }
    Arrays.sort(lengths);
    final int middle = lengths.length / 2;
    return lengths.length % 2 == 1
        ? lengths[middle] : (int) (((long) lengths[middle - 1] + lengths[middle]) / 2);
  }

  /**
   * Computes the code point cut applied before tokenizing, the token limit times the median
   * code point length of the vocabulary tokens. A long text is cut here first so tokenizing
   * never walks far past the text the token limit keeps.
   *
   * @param medianCodePoints The median code point length of the vocabulary tokens; negative
   *                         for an empty vocabulary.
   * @param maxTokens        The token limit.
   * @return The code point limit, capped to {@link Integer#MAX_VALUE}.
   */
  private static int maxCodePoints(int medianCodePoints, int maxTokens) {
    if (maxTokens == Integer.MAX_VALUE || medianCodePoints < 0) {
      return Integer.MAX_VALUE;
    }
    return (int) Math.min((long) maxTokens * medianCodePoints, Integer.MAX_VALUE);
  }

  /**
   * Loads a static embedding model from a model directory, detecting the tokenizer family from
   * the files present and reading the pooling switch ({@code normalize}) from the model's
   * {@code config.json}.
   *
   * <p>A directory with a {@code vocab.txt} is a WordPiece model; its casing is read from
   * {@code do_lower_case} in {@code tokenizer_config.json}. A {@code strip_accents} that
   * explicitly disagrees with {@code do_lower_case} cannot be represented by the single
   * lower-case switch of {@link #load(Path, Path, Casing, Normalization)} and is rejected. When
   * absent or {@code null}, it follows the BERT convention of
   * stripping accents exactly when lower-casing. When both layouts are present, the
   * {@code vocab.txt} wins.</p>
   *
   * <p>A directory with a Unigram {@code tokenizer.json} is a Model2Vec Unigram model. Its
   * vocabulary, scores, precompiled normalizer, and supported post-normalization steps are read
   * directly from JSON. A separate-file SentencePiece directory carries a trained model
   * ({@code sentencepiece.bpe.model}, {@code spiece.model}, or {@code tokenizer.model}) next to
   * the JSON vocabulary and uses it for normalization and segmentation.</p>
   *
   * @param modelDirectory The model directory. Must not be {@code null} and must be a
   *                       directory.
   * @return The loaded model.
   * @throws IllegalArgumentException Thrown if {@code modelDirectory} is {@code null} or not a
   *     directory.
   * @throws InvalidFormatException Thrown if neither layout's files are present, a required
   *     file is missing, a configuration file is malformed or lacks its field, the accent
   *     handling is not representable, or the tokenizer and the embedding matrix disagree.
   * @throws IOException Thrown if reading a file fails.
   */
  public static StaticEmbeddingModel load(Path modelDirectory) throws IOException {
    ParamChecks.requireNonNullArg(modelDirectory, "modelDirectory");
    if (!Files.isDirectory(modelDirectory)) {
      throw new IllegalArgumentException(
          "Model directory does not exist or is not a directory: " + modelDirectory);
    }
    final Path termsFile = modelDirectory.resolve(ModelFileNames.TERMS);
    final List<String> termLines = Files.isRegularFile(termsFile)
        ? Files.readAllLines(termsFile) : List.of();
    final Path vocabularyFile = modelDirectory.resolve(ModelFileNames.VOCABULARY);
    if (Files.isRegularFile(vocabularyFile)) {
      return loadWordpieceDirectory(modelDirectory, vocabularyFile, termLines,
          termsFile.toString());
    }
    final Path sentencePieceModelFile = ModelFileNames.firstRegularFile(modelDirectory,
        ModelFileNames.SENTENCEPIECE_MODELS);
    final Path tokenizerJsonFile = modelDirectory.resolve(ModelFileNames.TOKENIZER_JSON);
    if (sentencePieceModelFile != null && Files.isRegularFile(tokenizerJsonFile)) {
      final Path configFile = requiredFile(modelDirectory, ModelFileNames.CONFIG);
      return loadSentencePiece(sentencePieceModelFile, tokenizerJsonFile,
          requiredFile(modelDirectory, ModelFileNames.SAFETENSORS),
          requiredNormalize(configFile), termLines, termsFile.toString(),
          maxTokens(configFile));
    }
    if (Files.isRegularFile(tokenizerJsonFile)) {
      final Path configFile = requiredFile(modelDirectory, ModelFileNames.CONFIG);
      return loadModel2VecUnigram(tokenizerJsonFile,
          requiredFile(modelDirectory, ModelFileNames.SAFETENSORS),
          requiredNormalize(configFile), termLines, termsFile.toString(),
          maxTokens(configFile));
    }
    throw new InvalidFormatException("Model directory " + modelDirectory + " has neither a "
        + ModelFileNames.VOCABULARY + " (WordPiece layout) nor a "
        + ModelFileNames.TOKENIZER_JSON + " (Unigram layout)");
  }

  /** Loads a self-contained Model2Vec Unigram directory. */
  private static StaticEmbeddingModel loadModel2VecUnigram(
      Path tokenizerJsonFile, Path safetensorsFile, Normalization normalization,
      List<String> termLines, String termsSourceName, int maxTokens) throws IOException {
    final EmbeddingVocabulary vocabulary =
        EmbeddingVocabulary.fromTokenizerJson(tokenizerJsonFile);
    final TermTable terms = TermTable.of(termLines, vocabulary.size(), termsSourceName);
    final Model2VecUnigramTokenizer tokenizer;
    try {
      tokenizer = Model2VecUnigramTokenizer.load(tokenizerJsonFile);
    } catch (InvalidFormatException e) {
      throw new InvalidFormatException("Unigram model needs either a self-contained "
          + "tokenizer.json or a trained SentencePiece .model file: " + e.getMessage(), e);
    }
    requireVocabularyCoverage(tokenizer, vocabulary, tokenizerJsonFile);
    final Matrix matrix = readMatrix(vocabulary, terms.size(), safetensorsFile,
        tokenizerJsonFile.toString());
    final IntPredicate skipPieceId =
        id -> tokenizer.isUnknown(id) || tokenizer.isControl(id);
    return new StaticEmbeddingModel(matrix, vocabulary, tokenizer, skipPieceId,
        normalization == Normalization.L2,
        specialRows(vocabulary, SENTENCEPIECE_SPECIAL_TOKENS, vocabulary.size() + terms.size(),
            tokenizer.vocabularySize(), skipPieceId, tokenizer::idToPiece),
        terms, maxTokens);
  }

  /** Verifies the self-contained tokenizer and matrix vocabulary agree. */
  private static void requireVocabularyCoverage(
      Model2VecUnigramTokenizer tokenizer, EmbeddingVocabulary vocabulary,
      Path tokenizerJsonFile) throws InvalidFormatException {
    for (int id = 0; id < tokenizer.vocabularySize(); id++) {
      if (!tokenizer.isUnknown(id) && !tokenizer.isControl(id)
          && vocabulary.id(tokenizer.idToPiece(id)) < 0) {
        throw new InvalidFormatException(tokenizerJsonFile + " defines tokenizer piece '"
            + tokenizer.idToPiece(id) + "' without a matrix row");
      }
    }
  }

  /**
   * Loads the WordPiece directory layout, reading the tokenizer and pooling switches from the
   * model's own configuration files.
   *
   * @param modelDirectory  The model directory.
   * @param vocabularyFile  The directory's {@code vocab.txt}.
   * @param termLines       The directory's terms in row order; empty without a terms file.
   * @param termsSourceName The terms' source, for error messages.
   * @return The loaded model.
   * @throws IOException Thrown if reading a file fails.
   */
  private static StaticEmbeddingModel loadWordpieceDirectory(Path modelDirectory,
                                                             Path vocabularyFile,
                                                             List<String> termLines,
                                                             String termsSourceName)
      throws IOException {
    final Path safetensorsFile = requiredFile(modelDirectory, ModelFileNames.SAFETENSORS);
    final Path tokenizerConfigFile =
        requiredFile(modelDirectory, ModelFileNames.TOKENIZER_CONFIG);
    final Path configFile = requiredFile(modelDirectory, ModelFileNames.CONFIG);
    final Normalization normalization = requiredNormalize(configFile);
    final Boolean lowerCase =
        FlatJsonFields.topLevelBoolean(tokenizerConfigFile, "do_lower_case");
    if (lowerCase == null) {
      throw new InvalidFormatException(tokenizerConfigFile + " has no boolean "
          + "'do_lower_case' field; use load(vocabularyFile, safetensorsFile, casing, "
          + "normalization) and choose explicitly");
    }
    final Boolean stripAccents =
        FlatJsonFields.topLevelBoolean(tokenizerConfigFile, "strip_accents");
    if (stripAccents != null && !stripAccents.equals(lowerCase)) {
      throw new InvalidFormatException(tokenizerConfigFile + " sets strip_accents="
          + stripAccents + " against do_lower_case=" + lowerCase + "; the single lower-case "
          + "switch strips accents exactly when lower-casing, so this model must be loaded "
          + "with load(vocabularyFile, safetensorsFile, casing, normalization) after making "
          + "that choice explicitly");
    }
    return loadWordpiece(vocabularyFile, safetensorsFile,
        lowerCase ? Casing.UNCASED : Casing.CASED, normalization, termLines, termsSourceName,
        maxTokens(configFile));
  }

  /**
   * Reads the token limit out of a model's {@code config.json}: its {@code max_length} field,
   * {@value #DEFAULT_MAX_TOKENS} when the field is absent, and no limit when it is JSON
   * {@code null}, as Model2Vec reads it.
   *
   * @param configFile The {@code config.json} file.
   * @return The token limit, {@link Integer#MAX_VALUE} for no limit.
   * @throws InvalidFormatException Thrown if {@code max_length} is neither a positive integer
   *     nor {@code null}.
   * @throws IOException Thrown if reading the file fails.
   */
  private static int maxTokens(Path configFile) throws IOException {
    return FlatJsonFields.topLevelPositiveInt(configFile, MAX_LENGTH_FIELD, DEFAULT_MAX_TOKENS,
        Integer.MAX_VALUE);
  }

  /**
   * Reads the required {@code normalize} switch out of a model's {@code config.json}, rejecting
   * a configuration whose {@code pooling} field declares anything but the mean pooling this
   * model implements. A table distilled with another pooling operation is rejected.
   *
   * @param configFile The {@code config.json} file.
   * @return The corresponding {@link Normalization}.
   * @throws InvalidFormatException Thrown if the {@code normalize} field is missing or not a
   *     boolean, or the {@code pooling} field declares a pooling other than {@code "mean"}.
   * @throws IOException Thrown if reading the file fails.
   */
  private static Normalization requiredNormalize(Path configFile) throws IOException {
    final String pooling = FlatJsonFields.topLevelString(configFile, "pooling");
    if (pooling != null && !MEAN_POOLING.equals(pooling)) {
      throw new InvalidFormatException(configFile + " declares pooling '" + pooling
          + "' but only '" + MEAN_POOLING + "' pooling is implemented");
    }
    final Boolean normalize = FlatJsonFields.topLevelBoolean(configFile, "normalize");
    if (normalize == null) {
      throw new InvalidFormatException(configFile + " has no boolean 'normalize' field; "
          + "use the explicit load overloads and specify the normalization");
    }
    return normalize ? Normalization.L2 : Normalization.NONE;
  }

  /**
   * {@return the named file in the directory, requiring it to exist as a regular file}
   *
   * @param modelDirectory The model directory.
   * @param name           The required file name.
   * @throws InvalidFormatException Thrown if the file is absent.
   */
  private static Path requiredFile(Path modelDirectory, String name)
      throws InvalidFormatException {
    final Path file = modelDirectory.resolve(name);
    if (!Files.isRegularFile(file)) {
      throw new InvalidFormatException("Model directory " + modelDirectory + " has no "
          + name + "; for a different layout, use the explicit load overloads");
    }
    return file;
  }

  /**
   * Loads a WordPiece static embedding model from a BERT-style {@code vocab.txt} and a
   * safetensors weight file. No model is bundled with this module; the caller supplies the
   * files. The model pools at most 512 tokens per text; {@link #withMaxTokens(int)} sets
   * another limit.
   *
   * @param vocabularyFile   The {@code vocab.txt} file: one token per line, line number is the
   *                         token's row id. Must not be {@code null}, must exist, and must
   *                         contain the {@code [UNK]} token. The {@code [CLS]} and {@code [SEP]}
   *                         delimiter tokens are optional: a distilled table that dropped them
   *                         (as Model2Vec does) still loads, because they are never pooled.
   * @param safetensorsFile  The {@code model.safetensors} file. Must not be {@code null} and
   *                         must exist, and must contain exactly one 2-D float tensor
   *                         (the embedding matrix) whose row count matches the vocabulary size,
   *                         or an integer {@code "mapping"} tensor that names the matrix row of
   *                         every token. An optional 1-D floating-point tensor named
   *                         {@code "weights"}, one scalar per vocabulary row, is used as a
   *                         per-token pooling weight when present.
   * @param casing           Whether the tokenizer lower-cases and strips accents
   *                         ({@link Casing#UNCASED}) or preserves case ({@link Casing#CASED}).
   * @param normalization    Whether {@link #embed(String)} L2-normalizes its result
   *                         ({@link Normalization#L2}) or not ({@link Normalization#NONE}).
   * @return The loaded model.
   * @throws IllegalArgumentException Thrown if an argument is {@code null} or a file is
   *     missing.
   * @throws InvalidFormatException Thrown if a file is malformed, the vocabulary lacks the
   *     {@code [UNK]} token, or the vocabulary size and the embedding matrix's row count
   *     disagree.
   * @throws IOException Thrown if reading a file fails.
   */
  public static StaticEmbeddingModel load(Path vocabularyFile, Path safetensorsFile,
                                           Casing casing, Normalization normalization)
      throws IOException {
    return loadWordpiece(vocabularyFile, safetensorsFile, casing, normalization, List.of(),
        ModelFileNames.TERMS, DEFAULT_MAX_TOKENS);
  }

  /**
   * Loads the WordPiece layout with an optional term table.
   *
   * @param vocabularyFile  The {@code vocab.txt} file.
   * @param safetensorsFile The {@code model.safetensors} file.
   * @param casing          The tokenizer's casing.
   * @param normalization   The pooling normalization.
   * @param termLines       The terms in row order; empty without a term table.
   * @param termsSourceName The terms' source, for error messages.
   * @param maxTokens       The most tokens pooled per text.
   * @return The loaded model.
   * @throws IOException Thrown if reading a file fails.
   */
  private static StaticEmbeddingModel loadWordpiece(Path vocabularyFile, Path safetensorsFile,
                                                    Casing casing, Normalization normalization,
                                                    List<String> termLines,
                                                    String termsSourceName, int maxTokens)
      throws IOException {
    ModelFileNames.requireRegularFile(vocabularyFile, "vocabularyFile");
    ModelFileNames.requireRegularFile(safetensorsFile, "safetensorsFile");
    ParamChecks.requireNonNullArg(casing, "casing");
    ParamChecks.requireNonNullArg(normalization, "normalization");
    final EmbeddingVocabulary vocabulary = EmbeddingVocabulary.fromVocabTxt(vocabularyFile);
    final TermTable terms = TermTable.of(termLines, vocabulary.size(), termsSourceName);
    final Matrix matrix = readMatrix(vocabulary, terms.size(), safetensorsFile,
        vocabularyFile.toString());
    final int unknownId = vocabulary.id(WordpieceTokenizer.BERT_UNK_TOKEN);
    if (unknownId < 0) {
      throw new InvalidFormatException("Vocabulary " + vocabularyFile + " has no "
          + WordpieceTokenizer.BERT_UNK_TOKEN + " token; a WordPiece embedding model needs an "
          + "unknown token as the fallback for out-of-vocabulary text");
    }
    final WordpieceEncoder tokenizer =
        wordpieceEncoder(vocabulary, casing == Casing.UNCASED, unknownId);
    // Pooling skips [CLS] and [SEP] by id; when absent they map to the unknown id, which is
    // skipped the same way. A negative id is the absent sentinel and matches no emitted piece.
    final int classificationId = vocabulary.id(WordpieceTokenizer.BERT_CLS_TOKEN);
    final int separatorId = vocabulary.id(WordpieceTokenizer.BERT_SEP_TOKEN);
    final IntPredicate skipPieceId =
        id -> id == unknownId || id == classificationId || id == separatorId;
    return new StaticEmbeddingModel(matrix, vocabulary, tokenizer, skipPieceId,
        normalization == Normalization.L2,
        specialRows(vocabulary, WORDPIECE_SPECIAL_TOKENS, vocabulary.size() + terms.size()),
        terms, maxTokens);
  }

  /**
   * Builds the WordPiece encoder, mapping {@code [CLS]} and {@code [SEP]} onto the unknown row
   * when the distilled vocabulary dropped them. A static embedding table mean-pools its content
   * pieces and never pools the delimiters, so distillers routinely remove
   * {@code [CLS]}/{@code [SEP]} from the table; the encoder still wraps every encoding in them
   * and needs an id for each, and pooling skips them regardless of their ids, so pointing the
   * absent delimiter tokens at the unknown row makes the model loadable without changing which
   * pieces are pooled.
   *
   * @param vocabulary The matrix row vocabulary; must contain the unknown token.
   * @param lowerCase  Whether the tokenizer lower-cases and strips accents.
   * @param unknownId  The unknown token's row, reused as the id of {@code [CLS]} or
   *                   {@code [SEP]} when that token is absent.
   * @return The encoder.
   */
  private static WordpieceEncoder wordpieceEncoder(EmbeddingVocabulary vocabulary,
                                                   boolean lowerCase, int unknownId) {
    if (vocabulary.id(WordpieceTokenizer.BERT_CLS_TOKEN) >= 0
        && vocabulary.id(WordpieceTokenizer.BERT_SEP_TOKEN) >= 0) {
      return new WordpieceEncoder(vocabulary.orderedTokens(), lowerCase);
    }
    final List<String> tokens = vocabulary.orderedTokens();
    final Map<String, Integer> ids = new HashMap<>(tokens.size() * 2);
    for (int id = 0; id < tokens.size(); id++) {
      ids.put(tokens.get(id), id);
    }
    ids.putIfAbsent(WordpieceTokenizer.BERT_CLS_TOKEN, unknownId);
    ids.putIfAbsent(WordpieceTokenizer.BERT_SEP_TOKEN, unknownId);
    return new WordpieceEncoder(ids, lowerCase, WordpieceTokenizer.BERT_CLS_TOKEN,
        WordpieceTokenizer.BERT_SEP_TOKEN, WordpieceTokenizer.BERT_UNK_TOKEN);
  }

  /**
   * Loads a SentencePiece static embedding model from a trained SentencePiece {@code .model}
   * file, the Unigram {@code tokenizer.json} naming the matrix rows, and a safetensors weight
   * file. No model is bundled with this module; the caller supplies the files. The model pools
   * at most 512 tokens per text; {@link #withMaxTokens(int)} sets another limit.
   *
   * <p>The {@code .model} file carries the model's own text normalizer and segmentation state,
   * so there is no casing switch. The two vocabulary files may order or offset their ids
   * differently: matrix rows are resolved by piece string, and every piece the tokenizer can
   * emit (except its control and unknown pieces, which are never pooled) must be present in the
   * {@code tokenizer.json} vocabulary, verified once at load time.</p>
   *
   * @param sentencePieceModelFile The trained SentencePiece {@code .model} file. Must not be
   *                               {@code null} and must exist.
   * @param tokenizerJsonFile      The Unigram {@code tokenizer.json} file; its
   *                               {@code model.vocab} list order is the matrix row order, with
   *                               {@code added_tokens} overlaid. Must not be {@code null} and
   *                               must exist.
   * @param safetensorsFile        The {@code model.safetensors} file. Must not be {@code null}
   *                               and must exist, and must contain exactly one 2-D float tensor
   *                               (the embedding matrix) whose row count matches the vocabulary
   *                               size, or an integer {@code "mapping"} tensor that names the
   *                               matrix row of every token. An optional 1-D floating-point
   *                               tensor named {@code "weights"}, one scalar per vocabulary row,
   *                               is used as a per-token pooling weight when present.
   * @param normalization          Whether {@link #embed(String)} L2-normalizes its result
   *                               ({@link Normalization#L2}) or not ({@link Normalization#NONE}).
   * @return The loaded model.
   * @throws IllegalArgumentException Thrown if an argument is {@code null} or a file is
   *     missing.
   * @throws InvalidFormatException Thrown if a file is malformed, the vocabulary size and the
   *     embedding matrix's row count disagree, or the tokenizer emits pieces the vocabulary
   *     does not map.
   * @throws IOException Thrown if reading a file fails.
   */
  public static StaticEmbeddingModel loadSentencePiece(Path sentencePieceModelFile,
                                                        Path tokenizerJsonFile,
                                                        Path safetensorsFile,
                                                        Normalization normalization)
      throws IOException {
    return loadSentencePiece(sentencePieceModelFile, tokenizerJsonFile, safetensorsFile,
        normalization, List.of(), ModelFileNames.TERMS, DEFAULT_MAX_TOKENS);
  }

  /**
   * Loads the SentencePiece layout with an optional term table.
   *
   * @param sentencePieceModelFile The trained SentencePiece {@code .model} file.
   * @param tokenizerJsonFile      The Unigram {@code tokenizer.json} file.
   * @param safetensorsFile        The {@code model.safetensors} file.
   * @param normalization          The pooling normalization.
   * @param termLines              The terms in row order; empty without a term table.
   * @param termsSourceName        The terms' source, for error messages.
   * @param maxTokens              The most tokens pooled per text.
   * @return The loaded model.
   * @throws IOException Thrown if reading a file fails.
   */
  private static StaticEmbeddingModel loadSentencePiece(Path sentencePieceModelFile,
                                                        Path tokenizerJsonFile,
                                                        Path safetensorsFile,
                                                        Normalization normalization,
                                                        List<String> termLines,
                                                        String termsSourceName,
                                                        int maxTokens)
      throws IOException {
    ModelFileNames.requireRegularFile(sentencePieceModelFile, "sentencePieceModelFile");
    ModelFileNames.requireRegularFile(tokenizerJsonFile, "tokenizerJsonFile");
    ModelFileNames.requireRegularFile(safetensorsFile, "safetensorsFile");
    ParamChecks.requireNonNullArg(normalization, "normalization");
    final EmbeddingVocabulary vocabulary =
        EmbeddingVocabulary.fromTokenizerJson(tokenizerJsonFile);
    final TermTable terms = TermTable.of(termLines, vocabulary.size(), termsSourceName);
    final SentencePieceTokenizer tokenizer =
        SentencePieceTokenizer.load(sentencePieceModelFile);
    requireVocabularyCoverage(tokenizer, vocabulary, sentencePieceModelFile, tokenizerJsonFile);
    final Matrix matrix = readMatrix(vocabulary, terms.size(), safetensorsFile,
        tokenizerJsonFile.toString());
    final IntPredicate skipPieceId =
        id -> tokenizer.isUnknown(id) || tokenizer.isControl(id);
    return new StaticEmbeddingModel(matrix, vocabulary, tokenizer, skipPieceId,
        normalization == Normalization.L2,
        specialRows(vocabulary, SENTENCEPIECE_SPECIAL_TOKENS, vocabulary.size() + terms.size(),
            tokenizer.vocabularySize(), skipPieceId, tokenizer::idToPiece),
        terms, maxTokens);
  }

  /**
   * Verifies once at load time that every piece the tokenizer can emit maps to a matrix row, so
   * embedding never meets an unmapped piece. Control and unknown pieces are exempt: they are
   * never pooled, and a distillation legitimately drops them from the matrix.
   *
   * @param tokenizer              The loaded SentencePiece tokenizer.
   * @param vocabulary             The matrix row vocabulary.
   * @param sentencePieceModelFile The tokenizer's source file, for error messages.
   * @param tokenizerJsonFile      The vocabulary's source file, for error messages.
   * @throws InvalidFormatException Thrown if a poolable piece has no matrix row.
   */
  private static void requireVocabularyCoverage(SentencePieceTokenizer tokenizer,
                                                EmbeddingVocabulary vocabulary,
                                                Path sentencePieceModelFile,
                                                Path tokenizerJsonFile)
      throws InvalidFormatException {
    int missing = 0;
    final StringBuilder samples = new StringBuilder();
    for (int id = 0; id < tokenizer.vocabularySize(); id++) {
      if (tokenizer.isUnknown(id) || tokenizer.isControl(id)) {
        continue;
      }
      if (vocabulary.id(tokenizer.idToPiece(id)) < 0) {
        if (missing < 5) {
          if (missing > 0) {
            samples.append(", ");
          }
          samples.append('\'').append(tokenizer.idToPiece(id)).append('\'');
        }
        missing++;
      }
    }
    if (missing > 0) {
      throw new InvalidFormatException(sentencePieceModelFile + " defines " + missing
          + " pieces that " + tokenizerJsonFile + " does not map to a matrix row (first: "
          + samples + "); these files do not belong to the same model");
    }
  }

  /**
   * The embedding table and its optional token mapping and per-token weights, as read from a
   * safetensors file.
   *
   * @param embeddings The table, row-major.
   * @param tableRows  The table row of every model row, or {@code null} when model row
   *                   {@code i} is table row {@code i}.
   * @param weights    The weight of every model row, or {@code null} without weights.
   * @param dimension  The table's column count.
   */
  private record Matrix(float[] embeddings, int[] tableRows, float[] weights, int dimension) {
  }

  /**
   * Reads the embedding matrix and the optional {@code weights} tensor, holding both to the
   * model's row count: the vocabulary's size plus the term count. When the file carries a
   * {@code mapping} tensor, as a Model2Vec table with a quantized vocabulary does, the matrix
   * may hold fewer rows, and each model row reads the matrix row the mapping names. The table
   * stays as stored: model rows that share a matrix row share its memory.
   *
   * @param vocabulary           The matrix row vocabulary.
   * @param termCount            The number of term rows after the vocabulary rows.
   * @param safetensorsFile      The safetensors file to read.
   * @param vocabularySourceName The vocabulary's source, for error messages.
   * @return The matrix, its optional weights, and its dimension.
   * @throws InvalidFormatException Thrown if the matrix's row count, the mapping's length or the
   *     weights tensor's length disagrees with the model's row count, the mapping names a row
   *     outside the matrix, or the matrix or the weights contain a non-finite value.
   * @throws IOException Thrown if reading the file fails.
   */
  private static Matrix readMatrix(EmbeddingVocabulary vocabulary, int termCount,
                                   Path safetensorsFile, String vocabularySourceName)
      throws IOException {
    final int expectedRows = vocabulary.size() + termCount;
    final SafetensorsFile tensors = SafetensorsFile.read(safetensorsFile);
    final String matrixName = tensors.singleMatrixTensorName();
    final TensorInfo matrixInfo = tensors.tensorInfo(matrixName);
    final boolean mapped = tensors.tensorNames().contains(MAPPING_TENSOR_NAME);
    if (!mapped && matrixInfo.shape()[0] != expectedRows) {
      throw new InvalidFormatException("Vocabulary " + vocabularySourceName + " has "
          + vocabulary.size() + " tokens"
          + (termCount > 0 ? " plus " + termCount + " terms" : "")
          + " but embedding matrix '" + matrixName + "' in "
          + safetensorsFile + " has " + matrixInfo.shape()[0] + " rows; these files do not "
          + "belong to the same model");
    }
    final int dimension = matrixInfo.shape()[1];
    if (dimension < 1) {
      throw new InvalidFormatException("Embedding matrix '" + matrixName + "' in "
          + safetensorsFile + " has dimension 0");
    }
    final float[] embeddings = tensors.readFloats(matrixName);
    // Distillation replaces non-finite teacher values with zero before writing. A non-finite
    // value therefore marks a corrupt or incompatible file and would contaminate similarities.
    for (int i = 0; i < embeddings.length; i++) {
      if (!Float.isFinite(embeddings[i])) {
        throw new InvalidFormatException("Embedding matrix '" + matrixName + "' in "
            + safetensorsFile + " holds the non-finite value " + embeddings[i] + " in row "
            + (i / dimension) + "; the matrix is corrupt");
      }
    }

    final int[] tableRows = mapped
        ? tableRows(tensors, matrixName, matrixInfo.shape()[0], expectedRows, safetensorsFile)
        : null;

    float[] weights = null;
    if (tensors.tensorNames().contains(WEIGHTS_TENSOR_NAME)) {
      final TensorInfo weightsInfo = tensors.tensorInfo(WEIGHTS_TENSOR_NAME);
      if (weightsInfo.shape().length != 1) {
        throw new InvalidFormatException("Tensor '" + WEIGHTS_TENSOR_NAME + "' in "
            + safetensorsFile + " must be 1-D, but its shape is "
            + Arrays.toString(weightsInfo.shape()));
      }
      weights = tensors.readFloats(WEIGHTS_TENSOR_NAME);
      if (weights.length != expectedRows) {
        throw new InvalidFormatException("Tensor '" + WEIGHTS_TENSOR_NAME + "' in "
            + safetensorsFile + " has " + weights.length + " elements but the model has "
            + expectedRows + " rows");
      }
      for (int row = 0; row < weights.length; row++) {
        if (!Float.isFinite(weights[row])) {
          throw new InvalidFormatException("Tensor '" + WEIGHTS_TENSOR_NAME + "' in "
              + safetensorsFile + " holds the non-finite value " + weights[row] + " in row "
              + row + "; the tensor is corrupt");
        }
      }
    }
    return new Matrix(embeddings, tableRows, weights, dimension);
  }

  /**
   * Reads and checks a token mapping: the matrix row of every model row.
   *
   * @param tensors         The open safetensors file.
   * @param matrixName      The matrix tensor's name, for error messages.
   * @param matrixRows      The matrix's row count.
   * @param expectedRows    The model's row count, which the mapping must cover.
   * @param safetensorsFile The file, for error messages.
   * @return The matrix row of every model row.
   * @throws InvalidFormatException Thrown if the mapping is not 1-D, its length differs from
   *     {@code expectedRows}, or it names a row outside the matrix.
   * @throws IOException Thrown if reading the file fails.
   */
  private static int[] tableRows(SafetensorsFile tensors, String matrixName, int matrixRows,
                                 int expectedRows, Path safetensorsFile) throws IOException {
    if (tensors.tensorInfo(MAPPING_TENSOR_NAME).shape().length != 1) {
      throw new InvalidFormatException("Tensor '" + MAPPING_TENSOR_NAME + "' in "
          + safetensorsFile + " must be 1-D, but its shape is "
          + Arrays.toString(tensors.tensorInfo(MAPPING_TENSOR_NAME).shape()));
    }
    final int[] mapping = tensors.readInts(MAPPING_TENSOR_NAME);
    if (mapping.length != expectedRows) {
      throw new InvalidFormatException("Tensor '" + MAPPING_TENSOR_NAME + "' in "
          + safetensorsFile + " has " + mapping.length + " elements but the model has "
          + expectedRows + " rows");
    }
    for (int token = 0; token < mapping.length; token++) {
      final int row = mapping[token];
      if (row < 0 || row >= matrixRows) {
        throw new InvalidFormatException("Tensor '" + MAPPING_TENSOR_NAME + "' in "
            + safetensorsFile + " points token " + token + " at row " + row
            + ", but embedding matrix '" + matrixName + "' has " + matrixRows + " rows");
      }
    }
    return mapping;
  }

  /**
   * {@return the L2 norm of every table row, precomputed for the neighbor scan}
   *
   * @param tableRowCount The number of table rows.
   */
  private double[] rowNorms(int tableRowCount) {
    final double[] rowNorms = new double[tableRowCount];
    for (int row = 0; row < tableRowCount; row++) {
      final int base = row * dimension;
      double sumOfSquares = 0;
      for (int d = 0; d < dimension; d++) {
        final float value = embeddings[base + d];
        sumOfSquares += (double) value * value;
      }
      rowNorms[row] = Math.sqrt(sumOfSquares);
    }
    return rowNorms;
  }

  /**
   * {@return the mask of rows holding special tokens, excluded from neighbor results; term rows
   * are never special}
   *
   * @param vocabulary    The matrix row vocabulary.
   * @param specialTokens The special-token strings of the model's convention; absent tokens do
   *                      not set a row in the mask.
   * @param totalRows     The model's row count, the vocabulary's size plus the term count.
   */
  private static boolean[] specialRows(EmbeddingVocabulary vocabulary,
                                       Set<String> specialTokens, int totalRows) {
    final boolean[] specialRows = new boolean[totalRows];
    for (final int row : vocabulary.specialRows()) {
      specialRows[row] = true;
    }
    for (final String special : specialTokens) {
      final int row = vocabulary.id(special);
      if (row >= 0) {
        specialRows[row] = true;
      }
    }
    return specialRows;
  }

  /**
   * {@return the mask of {@link #specialRows(EmbeddingVocabulary, Set, int)}, plus the rows of
   * the unknown and control pieces a SentencePiece or Unigram tokenizer declares}
   *
   * @param vocabulary    The matrix row vocabulary.
   * @param specialTokens The special-token strings of the model's convention.
   * @param totalRows     The model's row count, the vocabulary's size plus the term count.
   * @param pieceCount    The number of tokenizer pieces.
   * @param special       Whether a piece id is an unknown or control piece.
   * @param pieces        The piece text of a piece id.
   */
  private static boolean[] specialRows(EmbeddingVocabulary vocabulary,
                                       Set<String> specialTokens, int totalRows,
                                       int pieceCount, IntPredicate special,
                                       IntFunction<String> pieces) {
    final boolean[] specialRows = specialRows(vocabulary, specialTokens, totalRows);
    for (int id = 0; id < pieceCount; id++) {
      if (special.test(id)) {
        markSpecialRow(specialRows, vocabulary, pieces.apply(id));
      }
    }
    return specialRows;
  }

  /** Marks the row for {@code piece}, if the matrix vocabulary contains it. */
  private static void markSpecialRow(boolean[] specialRows, EmbeddingVocabulary vocabulary,
                                     String piece) {
    final int row = vocabulary.id(piece);
    if (row >= 0) {
      specialRows[row] = true;
    }
  }

  /**
   * {@inheritDoc}
   *
   * <p>A text with no in-vocabulary tokens yields a zero vector.</p>
   *
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  @Override
  public float[] embed(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    return embed(text instanceof String s ? s : text.toString());
  }

  /**
   * Embeds a piece of text.
   *
   * @param text The text to embed. Must not be {@code null}.
   * @return The pooled embedding vector, of length {@link #dimension()}. A text with no
   *     in-vocabulary tokens yields a zero vector.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}.
   */
  public float[] embed(String text) {
    ParamChecks.requireNonNullArg(text, "text");
    final double[] sum = new double[dimension];
    // IntConsumer needs a mutable counter for the pooled rows.
    final int[] pooled = new int[1];
    forEachPooledRow(truncated(text), row -> {
      final int base = tableRow(row) * dimension;
      if (weights == null) {
        for (int d = 0; d < dimension; d++) {
          sum[d] += embeddings[base + d];
        }
      } else {
        final float weight = weights[row];
        for (int d = 0; d < dimension; d++) {
          sum[d] += (double) embeddings[base + d] * weight;
        }
      }
      pooled[0]++;
    });
    final int denominator = Math.max(pooled[0], 1);
    final float[] pooledVector = new float[dimension];
    for (int d = 0; d < dimension; d++) {
      sum[d] /= denominator;
    }
    if (normalize) {
      double sumOfSquares = 0;
      for (final double value : sum) {
        sumOfSquares += value * value;
      }
      // Only the zero vector has no direction; it stays zero. The squares of float values
      // never underflow a double, so any other vector has a positive norm.
      final double norm = Math.sqrt(sumOfSquares);
      if (norm > 0) {
        for (int d = 0; d < dimension; d++) {
          pooledVector[d] = (float) (sum[d] / norm);
        }
      }
    } else {
      for (int d = 0; d < dimension; d++) {
        pooledVector[d] = finiteFloat(sum[d]);
      }
    }
    return pooledVector;
  }

  /** Converts a finite double to the nearest finite float value. */
  private float finiteFloat(double value) {
    if (value > Float.MAX_VALUE) {
      return Float.MAX_VALUE;
    }
    if (value < -Float.MAX_VALUE) {
      return -Float.MAX_VALUE;
    }
    return (float) value;
  }

  /**
   * {@return the text cut to the code point limit, or the text itself when it is shorter}
   *
   * @param text The text to embed.
   */
  private String truncated(String text) {
    if (text.length() <= maxCodePoints
        || text.codePointCount(0, text.length()) <= maxCodePoints) {
      return text;
    }
    return text.substring(0, text.offsetByCodePoints(0, maxCodePoints));
  }

  /**
   * Feeds every matrix row a text pools to the action, in text order: matched terms' rows where
   * the term table matches, and subword piece rows everywhere else. Without a term table, all
   * text follows the subword path. Pooling stops after {@link #maxTokens()} tokens, counting a
   * matched term as one token.
   *
   * @param text   The text to fold into rows.
   * @param action Receives each pooled row.
   */
  private void forEachPooledRow(String text, IntConsumer action) {
    final int[] budget = {maxTokens};
    if (terms.size() == 0) {
      forEachPieceRow(text, action, budget);
      return;
    }
    int cursor = 0;
    for (final TermTable.Match match : terms.matches(text)) {
      if (match.start() > cursor) {
        forEachPieceRow(text.substring(cursor, match.start()), action, budget);
      }
      if (budget[0] == 0) {
        return;
      }
      budget[0]--;
      action.accept(match.row());
      cursor = match.end();
    }
    if (cursor < text.length()) {
      forEachPieceRow(text.substring(cursor), action, budget);
    }
  }

  /**
   * Feeds the matrix row of every poolable subword piece of a text to the action, while the
   * token budget lasts. Every piece the tokenizer emits spends one token, unknown pieces and a
   * word-boundary marker that covers no character included: the limit is applied before the
   * unknown pieces are dropped, the same way for every tokenizer family. Only the frame pieces
   * a WordPiece encoder adds around an encoding, which cover no character and are never pooled,
   * spend nothing: Model2Vec encodes without them.
   *
   * @param text   The text to tokenize.
   * @param action Receives each piece's row.
   * @param budget The tokens left, a one-element array this method decrements.
   */
  private void forEachPieceRow(String text, IntConsumer action, int[] budget) {
    final List<SubwordPiece> pieces = tokenizer.encode(text);
    for (int i = 0; i < pieces.size() && budget[0] > 0; i++) {
      final SubwordPiece piece = pieces.get(i);
      final boolean skipped = skipPieceId.test(piece.id());
      if (skipped && piece.end() == piece.start()) {
        continue;
      }
      budget[0]--;
      if (skipped) {
        continue;
      }
      final int row = vocabulary.id(piece.piece());
      if (row < 0) {
        throw new IllegalStateException("Tokenizer produced piece '" + piece.piece()
            + "' without a matrix row after load-time vocabulary validation");
      }
      action.accept(row);
    }
  }

  /**
   * {@return the most tokens pooled per text: the {@code max_length} of the model's
   * configuration, 512 by default, or {@link Integer#MAX_VALUE} for no limit}
   */
  public int maxTokens() {
    return maxTokens;
  }

  /**
   * Returns a model that pools at most {@code maxTokens} tokens per text and otherwise embeds
   * as this model does. The returned model shares this model's table, tokenizer and term table,
   * so no file is read and little memory is used. Use it to give a model loaded through an
   * explicit file overload the {@code max_length} its configuration states, or to override the
   * limit a model directory's {@code config.json} sets.
   *
   * @param maxTokens The most tokens pooled per text, {@link Integer#MAX_VALUE} for no limit.
   *                  Must be positive.
   * @return A model with the given limit.
   * @throws IllegalArgumentException Thrown if {@code maxTokens} is not positive.
   */
  public StaticEmbeddingModel withMaxTokens(int maxTokens) {
    ParamChecks.requirePositive(maxTokens, "maxTokens");
    return new StaticEmbeddingModel(this, maxTokens);
  }

  /** {@inheritDoc} */
  @Override
  public int dimension() {
    return dimension;
  }

  /** {@return the number of subword tokens in this model's vocabulary, without term rows} */
  public int vocabularySize() {
    return vocabulary.size();
  }

  /**
   * {@return the number of term rows appended after the subword vocabulary, {@code 0} for a
   * model without a term table}
   */
  public int termCount() {
    return terms.size();
  }

  /**
   * Cosine similarity between two pieces of text's pooled embeddings.
   *
   * @param text1 The first text. Must not be {@code null}.
   * @param text2 The second text. Must not be {@code null}.
   * @return The cosine similarity, in {@code [-1, 1]}; {@code 0} when either text has no
   *     in-vocabulary tokens (an undefined direction, not an error).
   * @throws IllegalArgumentException Thrown if {@code text1} or {@code text2} is {@code null}.
   */
  public double similarity(String text1, String text2) {
    ParamChecks.requireNonNullArg(text1, "text1");
    ParamChecks.requireNonNullArg(text2, "text2");
    return cosineSimilarity(embed(text1), embed(text2));
  }

  /**
   * Finds the vocabulary tokens whose vectors are nearest a piece of text's pooled embedding,
   * most similar first. This is a brute-force scan over the whole table; a model with a term
   * table returns matching terms as neighbors like any token. Equal scores retain matrix row
   * order.
   *
   * @param text The query text. Must not be {@code null}.
   * @param topK The maximum number of results. Must be positive.
   * @return Up to {@code topK} neighbors, most similar first, excluding the model's special
   *     tokens; empty when {@code text} has no in-vocabulary tokens.
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null} or {@code topK} is
   *     less than 1.
   */
  public List<Neighbor> mostSimilar(String text, int topK) {
    ParamChecks.requireNonNullArg(text, "text");
    ParamChecks.requirePositive(topK, "topK");
    return nearestNeighbors(embed(text), topK, NO_EXCLUDED_ROWS);
  }

  /**
   * The classic word2vec analogy: {@code b} is to {@code a} as the results are to {@code c}
   * (computed as {@code embed(b) - embed(a) + embed(c)}), for example {@code analogy("man",
   * "king", "woman", 1)} for "man is to king as woman is to ?". Equal scores retain matrix row
   * order.
   *
   * @param a    The first term. Must not be {@code null}.
   * @param b    The second term. Must not be {@code null}.
   * @param c    The third term. Must not be {@code null}.
   * @param topK The maximum number of results. Must be positive.
   * @return Up to {@code topK} neighbors, most similar first, excluding the model's special
   *     tokens and every vocabulary token the three terms themselves tokenize to. The exclusion
   *     folds the terms exactly the way {@link #embed(String)} folds text, so on an uncased
   *     model a capitalized input excludes its lower-cased vocabulary row, and a multiword term
   *     excludes each of its word pieces.
   * @throws IllegalArgumentException Thrown if {@code a}, {@code b}, or {@code c} is
   *     {@code null}, or {@code topK} is less than 1.
   */
  public List<Neighbor> analogy(String a, String b, String c, int topK) {
    ParamChecks.requireNonNullArg(a, "a");
    ParamChecks.requireNonNullArg(b, "b");
    ParamChecks.requireNonNullArg(c, "c");
    ParamChecks.requirePositive(topK, "topK");
    final float[] va = embed(a);
    final float[] vb = embed(b);
    final float[] vc = embed(c);
    final double[] target = new double[dimension];
    for (int d = 0; d < dimension; d++) {
      target[d] = (double) vb[d] - va[d] + vc[d];
    }
    return nearestNeighbors(target, topK, excludedRows(a, b, c));
  }

  /**
   * {@return the rows the given terms pool, ascending and duplicate-free} The terms are cut and
   * folded through the model's own tokenizer exactly as {@link #embed(String)} does, which keeps
   * the exclusion case- and accent-insensitive on models that normalize.
   *
   * @param queryTerms The terms to fold and exclude.
   */
  private int[] excludedRows(String... queryTerms) {
    final SortedSet<Integer> rows = new TreeSet<>();
    for (final String queryTerm : queryTerms) {
      forEachPooledRow(truncated(queryTerm), rows::add);
    }
    final int[] sorted = new int[rows.size()];
    int i = 0;
    for (final int row : rows) {
      sorted[i++] = row;
    }
    return sorted;
  }

  /**
   * Scans the whole vocabulary for the rows nearest {@code query}, most similar first.
   *
   * @param query The query vector.
   * @param topK The maximum number of neighbors to return.
   * @param sortedExcludedRows Row ids to skip, in ascending order; the scan advances a single
   *     pointer through them as it visits rows in order.
   * @return Up to {@code topK} neighbors, most similar first; empty when {@code query} has no
   *     direction.
   */
  private List<Neighbor> nearestNeighbors(float[] query, int topK, int[] sortedExcludedRows) {
    final double[] widened = new double[query.length];
    for (int d = 0; d < query.length; d++) {
      widened[d] = query[d];
    }
    return nearestNeighbors(widened, topK, sortedExcludedRows);
  }

  /**
   * Scans the whole vocabulary for the rows nearest {@code query}, most similar first.
   *
   * @param query The query vector.
   * @param topK The maximum number of neighbors to return.
   * @param sortedExcludedRows Row ids to skip, in ascending order.
   * @return Up to {@code topK} neighbors, most similar first.
   */
  private List<Neighbor> nearestNeighbors(double[] query, int topK, int[] sortedExcludedRows) {
    final double queryNorm = norm(query);
    if (queryNorm == 0) {
      return List.of();
    }
    // The result cannot contain more entries than the matrix has rows.
    final TopK best = new TopK(Math.min(topK, rowCount));
    int nextExcluded = 0;
    for (int row = 0; row < rowCount; row++) {
      if (nextExcluded < sortedExcludedRows.length && sortedExcludedRows[nextExcluded] == row) {
        nextExcluded++;
        continue;
      }
      if (specialRows[row]) {
        continue;
      }
      final int tableRow = tableRow(row);
      final double rowNorm = rowNorms[tableRow];
      if (rowNorm == 0) {
        // A zero row has no direction; scored 0 rather than NaN from a 0/0 division.
        best.offer(row, 0.0);
        continue;
      }
      final int base = tableRow * dimension;
      // Keep four independent sums in the dot product.
      double dot0 = 0;
      double dot1 = 0;
      double dot2 = 0;
      double dot3 = 0;
      int d = 0;
      for (final int limit = dimension - 3; d < limit; d += 4) {
        dot0 += query[d] * embeddings[base + d];
        dot1 += query[d + 1] * embeddings[base + d + 1];
        dot2 += query[d + 2] * embeddings[base + d + 2];
        dot3 += query[d + 3] * embeddings[base + d + 3];
      }
      double dot = dot0 + dot1 + dot2 + dot3;
      for (; d < dimension; d++) {
        dot += query[d] * embeddings[base + d];
      }
      best.offer(row, boundedCosine(dot / (queryNorm * rowNorm)));
    }
    final Neighbor[] ordered = new Neighbor[best.size()];
    for (int i = ordered.length - 1; i >= 0; i--) {
      ordered[i] = new Neighbor(rowToken(best.minRow()), best.minSimilarity());
      best.removeMin();
    }
    return List.of(ordered);
  }

  /**
   * {@return the table row that holds the vector of a model row}
   *
   * @param row The model row.
   */
  private int tableRow(int row) {
    return tableRows == null ? row : tableRows[row];
  }

  /**
   * {@return the string of a matrix row: the vocabulary token of a subword row, the term of a
   * term row}
   *
   * @param row The matrix row.
   */
  private String rowToken(int row) {
    return row < vocabulary.size() ? vocabulary.token(row) : terms.term(row);
  }

  /**
   * {@return the cosine similarity of two vectors, or {@code 0} when either has no direction}
   *
   * @param a The first vector.
   * @param b The second vector, of the same length as {@code a}.
   */
  private double cosineSimilarity(float[] a, float[] b) {
    double dot = 0;
    double normASquared = 0;
    double normBSquared = 0;
    for (int d = 0; d < a.length; d++) {
      dot += (double) a[d] * b[d];
      normASquared += (double) a[d] * a[d];
      normBSquared += (double) b[d] * b[d];
    }
    final double denominator = Math.sqrt(normASquared) * Math.sqrt(normBSquared);
    return denominator == 0 ? 0.0 : boundedCosine(dot / denominator);
  }

  /**
   * {@return the L2 norm of a vector}
   *
   * @param vector The vector to measure.
   */
  private double norm(double[] vector) {
    double sumOfSquares = 0;
    for (final double value : vector) {
      sumOfSquares += value * value;
    }
    return Math.sqrt(sumOfSquares);
  }

  /** {@return a computed cosine bounded to its mathematical range} */
  private double boundedCosine(double similarity) {
    return Math.max(-1.0, Math.min(1.0, similarity));
  }

  /**
   * A bounded selection of the {@code k} highest-similarity rows, kept as a min-heap over
   * primitive parallel arrays. The root is the lowest-ranked retained candidate, which permits
   * one comparison for most scanned rows and avoids allocation per row.
   */
  private static final class TopK {

    private final double[] similarities;
    private final int[] rows;
    private int size;

    /**
     * Creates an empty selection.
     *
     * @param capacity The maximum number of rows to keep.
     */
    TopK(int capacity) {
      this.similarities = new double[capacity];
      this.rows = new int[capacity];
    }

    /**
     * Offers a candidate row, keeping it only if it ranks among the top {@code capacity}.
     *
     * @param row The candidate row id.
     * @param similarity The row's similarity to the query.
     */
    void offer(int row, double similarity) {
      if (size < similarities.length) {
        int i = size++;
        similarities[i] = similarity;
        rows[i] = row;
        while (i > 0) {
          final int parent = (i - 1) >>> 1;
          if (!isWeaker(i, parent)) {
            break;
          }
          swap(parent, i);
          i = parent;
        }
      } else if (isStronger(similarity, row, 0)) {
        similarities[0] = similarity;
        rows[0] = row;
        siftDown();
      }
    }

    /** {@return the number of rows currently held} */
    int size() {
      return size;
    }

    /** {@return the row id of the lowest-ranked retained candidate, the heap root} */
    int minRow() {
      return rows[0];
    }

    /** {@return the similarity of the lowest-ranked retained candidate, the heap root} */
    double minSimilarity() {
      return similarities[0];
    }

    /** Removes the lowest-ranked retained candidate, the heap root. */
    void removeMin() {
      size--;
      similarities[0] = similarities[size];
      rows[0] = rows[size];
      siftDown();
    }

    /** Restores the min-heap invariant from the root downward. */
    private void siftDown() {
      int i = 0;
      while (true) {
        final int left = 2 * i + 1;
        final int right = left + 1;
        int smallest = i;
        if (left < size && isWeaker(left, smallest)) {
          smallest = left;
        }
        if (right < size && isWeaker(right, smallest)) {
          smallest = right;
        }
        if (smallest == i) {
          return;
        }
        swap(i, smallest);
        i = smallest;
      }
    }

    /**
     * Tests whether one heap entry ranks below another. For equal scores, the later matrix row is
     * lower-ranked so that output ties retain row order.
     *
     * @param candidate The candidate heap index.
     * @param other The heap index to compare against.
     * @return {@code true} when {@code candidate} ranks below {@code other}.
     */
    private boolean isWeaker(int candidate, int other) {
      final int scoreOrder = Double.compare(similarities[candidate], similarities[other]);
      return scoreOrder < 0 || scoreOrder == 0 && rows[candidate] > rows[other];
    }

    /**
     * Tests whether a candidate ranks above a heap entry.
     *
     * @param similarity The candidate similarity.
     * @param row The candidate matrix row.
     * @param other The heap index to compare against.
     * @return {@code true} when the candidate ranks above {@code other}.
     */
    private boolean isStronger(double similarity, int row, int other) {
      final int scoreOrder = Double.compare(similarity, similarities[other]);
      return scoreOrder > 0 || scoreOrder == 0 && row < rows[other];
    }

    /**
     * Swaps two heap entries in both parallel arrays.
     *
     * @param i The first index.
     * @param j The second index.
     */
    private void swap(int i, int j) {
      final double similarity = similarities[i];
      similarities[i] = similarities[j];
      similarities[j] = similarity;
      final int row = rows[i];
      rows[i] = rows[j];
      rows[j] = row;
    }
  }
}
