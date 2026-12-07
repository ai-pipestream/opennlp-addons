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
package opennlp.embeddings.openvino;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.atomic.AtomicBoolean;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.embeddings.EmbeddingException;
import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;

/**
 * A {@link TextEmbedder} that runs a sentence-transformers model with OpenVINO in the JVM
 * process. Text is encoded on the host with the WordPiece encoder of OpenNLP core and the model
 * inputs {@code input_ids}, {@code attention_mask} and {@code token_type_ids} are passed as the
 * model declares them, in {@code I64} or {@code I32}. The sentence vector is read from a
 * {@code sentence_embedding} output of shape {@code [batch, hidden]} if the model has one;
 * otherwise the token vectors of the first {@code [batch, tokens, hidden]} output are pooled,
 * mean pooling summed in {@code double} over the positions whose attention mask is set. Text
 * longer than the maximum length is truncated, keeping the final separator token. Empty text is
 * run as the classification and separator tokens.
 *
 * <p>Instances are safe for concurrent use until {@link #close()} is called. The compiled model
 * is shared; every concurrent call takes an infer request of its own from a pool, which creates
 * a request when none is idle, so the pool grows to the highest number of concurrent calls and
 * stays at that size until {@link #close()}. Callers must not race {@link #close()} with
 * embedding calls.</p>
 */
@ThreadSafe
final class OpenVinoTextEmbedder implements TextEmbedder {

  /** The name of the token id input. */
  static final String INPUT_IDS = "input_ids";

  /** The name of the attention mask input. */
  static final String ATTENTION_MASK = "attention_mask";

  /** The name of the token type input. */
  static final String TOKEN_TYPE_IDS = "token_type_ids";

  /** The name of the output that holds pooled sentence vectors. */
  static final String SENTENCE_EMBEDDING = "sentence_embedding";

  private static final List<String> INPUT_NAMES =
      List.of(INPUT_IDS, ATTENTION_MASK, TOKEN_TYPE_IDS);
  private static final int IDS_ROLE = 0;
  private static final int MASK_ROLE = 1;
  private static final int POOLED_RANK = 2;
  private static final int TOKEN_RANK = 3;
  private static final String INFERENCE_FAILED = "OpenVINO inference failed.";

  private final OpenVinoLibrary library;
  private final WordpieceVocabulary vocabulary;
  private final Pooling pooling;
  private final boolean normalize;
  private final int maxLength;
  private final MemorySegment core;
  private final MemorySegment compiledModel;
  private final int[] inputRoles;
  private final int[] inputTypes;
  private final OpenVinoLibrary.Port output;
  private final boolean pooledOutput;
  private final PaddingStrategy padding;
  private final long padTokenId;
  private final int dimension;
  private final ConcurrentLinkedDeque<MemorySegment> idleRequests = new ConcurrentLinkedDeque<>();
  /** Every infer request created, idle or not. Guarded by itself. */
  private final List<MemorySegment> requests = new ArrayList<>();
  private final AtomicBoolean closed = new AtomicBoolean();

  /**
   * Takes ownership of a core and a compiled model and inspects the model.
   *
   * @param library The OpenVINO bindings.
   * @param core The core, freed by {@link #close()}.
   * @param compiledModel The compiled model, freed by {@link #close()}.
   * @param vocabulary The vocabulary.
   * @param settings The options.
   * @throws InvalidFormatException Thrown if the model has an input other than
   *     {@value #INPUT_IDS}, {@value #ATTENTION_MASK} and {@value #TOKEN_TYPE_IDS}, an input of
   *     another element type than {@code I64} or {@code I32}, no {@value #INPUT_IDS} input, or no
   *     floating-point output of shape {@code [batch, hidden]} or {@code [batch, tokens, hidden]}.
   * @throws IllegalArgumentException Thrown if padding is requested and the vocabulary has no
   *     padding token.
   * @throws IllegalStateException Thrown if an OpenVINO call fails.
   */
  private OpenVinoTextEmbedder(final OpenVinoLibrary library, final MemorySegment core,
      final MemorySegment compiledModel, final WordpieceVocabulary vocabulary,
      final EmbedderSettings settings) throws InvalidFormatException {
    this.library = library;
    this.core = core;
    this.compiledModel = compiledModel;
    this.vocabulary = vocabulary;
    this.pooling = settings.pooling();
    this.normalize = settings.normalize();
    this.maxLength = settings.maxLength();
    final List<OpenVinoLibrary.Port> inputs = library.inputs(compiledModel);
    this.inputRoles = new int[inputs.size()];
    this.inputTypes = new int[inputs.size()];
    boolean hasIds = false;
    boolean hasMask = false;
    for (final OpenVinoLibrary.Port input : inputs) {
      final int role = INPUT_NAMES.indexOf(input.name());
      if (role < 0) {
        throw new InvalidFormatException("The model input " + input.name()
            + " is not one of " + INPUT_NAMES);
      }
      if (input.elementType() != OpenVinoLibrary.ELEMENT_I64
          && input.elementType() != OpenVinoLibrary.ELEMENT_I32) {
        throw new InvalidFormatException("The model input " + input.name()
            + " must be of element type I64 or I32, but is of type " + input.elementType());
      }
      inputRoles[input.index()] = role;
      inputTypes[input.index()] = input.elementType();
      hasIds |= role == IDS_ROLE;
      hasMask |= role == MASK_ROLE;
    }
    if (!hasIds) {
      throw new InvalidFormatException("The model has no " + INPUT_IDS + " input");
    }
    this.output = selectOutput(library.outputs(compiledModel));
    this.pooledOutput = output.rank() == POOLED_RANK;
    this.padding = resolvePadding(settings.padding(), hasMask, pooledOutput,
        vocabulary.hasPadToken());
    this.padTokenId = padding == PaddingStrategy.EXACT_LENGTH ? 0 : vocabulary.padTokenId();
    if (output.lastDimension() > 0 && output.lastDimension() <= Integer.MAX_VALUE) {
      this.dimension = (int) output.lastDimension();
    } else {
      final long[] empty = vocabulary.encode("", maxLength);
      final int width = padding == PaddingStrategy.MAX_LENGTH ? maxLength : empty.length;
      try {
        this.dimension = run(new long[][] {empty}, width, 0)[0].length;
      } catch (final RuntimeException e) {
        freeRequests();
        throw e;
      }
    }
  }

  /**
   * Compiles a model and creates an embedder for it.
   *
   * @param library The OpenVINO bindings.
   * @param model The ONNX or IR model file.
   * @param vocabulary The vocabulary.
   * @param settings The options.
   * @return The embedder, which owns every native object it created.
   * @throws InvalidFormatException Thrown if the model does not have the inputs and outputs of a
   *     sentence-transformers model, see the constructor.
   * @throws IllegalArgumentException Thrown if padding is requested and the vocabulary has no
   *     padding token.
   * @throws IllegalStateException Thrown if an OpenVINO call fails, for example because the
   *     model cannot be read or the device cannot compile it.
   */
  static OpenVinoTextEmbedder open(final OpenVinoLibrary library, final Path model,
      final WordpieceVocabulary vocabulary, final EmbedderSettings settings)
      throws InvalidFormatException {
    final MemorySegment core = library.createCore();
    MemorySegment compiledModel = null;
    try {
      compiledModel = library.compileModel(core, model, settings.device(),
          settings.inferencePrecision());
      return new OpenVinoTextEmbedder(library, core, compiledModel, vocabulary, settings);
    } catch (final InvalidFormatException | RuntimeException e) {
      if (compiledModel != null) {
        library.freeCompiledModel(compiledModel);
      }
      library.freeCore(core);
      throw e;
    }
  }

  /**
   * Selects the padding strategy for {@link PaddingStrategy#AUTO} and checks an explicit one.
   *
   * @param requested The requested strategy.
   * @param hasMask {@code true} if the model has an {@value #ATTENTION_MASK} input.
   * @param pooledOutput {@code true} if the vector is read from a {@code [batch, hidden]} output.
   * @param hasPadToken {@code true} if the vocabulary has a padding token.
   * @return {@code requested} unless it is {@link PaddingStrategy#AUTO}, which becomes
   *     {@link PaddingStrategy#LONGEST} if the model masks padding out of a token output and the
   *     vocabulary has a padding token, and {@link PaddingStrategy#EXACT_LENGTH} otherwise.
   * @throws IllegalArgumentException Thrown if padding is requested and the vocabulary has no
   *     padding token.
   */
  static PaddingStrategy resolvePadding(final PaddingStrategy requested, final boolean hasMask,
      final boolean pooledOutput, final boolean hasPadToken) {
    if (requested == PaddingStrategy.AUTO) {
      return hasMask && !pooledOutput && hasPadToken
          ? PaddingStrategy.LONGEST : PaddingStrategy.EXACT_LENGTH;
    }
    if (requested != PaddingStrategy.EXACT_LENGTH && !hasPadToken) {
      throw new IllegalArgumentException("padding " + requested
          + " needs a padding token, but the vocabulary has none");
    }
    return requested;
  }

  /**
   * Selects the output the sentence vector is read from: a {@value #SENTENCE_EMBEDDING} output of
   * rank 2 if present, otherwise the first output of rank 3, otherwise the first of rank 2. Only
   * floating-point outputs are considered.
   *
   * @param outputs The outputs of the model, in index order.
   * @return The selected output.
   * @throws InvalidFormatException Thrown if no floating-point output has rank 2 or 3.
   */
  static OpenVinoLibrary.Port selectOutput(final List<OpenVinoLibrary.Port> outputs)
      throws InvalidFormatException {
    OpenVinoLibrary.Port pooled = null;
    OpenVinoLibrary.Port tokens = null;
    for (final OpenVinoLibrary.Port candidate : outputs) {
      if (FloatFormat.ofCode(candidate.elementType()) == null) {
        continue;
      }
      if (candidate.rank() == POOLED_RANK && SENTENCE_EMBEDDING.equals(candidate.name())) {
        return candidate;
      }
      if (candidate.rank() == TOKEN_RANK && tokens == null) {
        tokens = candidate;
      }
      if (candidate.rank() == POOLED_RANK && pooled == null) {
        pooled = candidate;
      }
    }
    if (tokens != null) {
      return tokens;
    }
    if (pooled != null) {
      return pooled;
    }
    throw new InvalidFormatException(
        "The model has no output of shape [batch, hidden] or [batch, tokens, hidden]");
  }

  /**
   * {@inheritDoc}
   *
   * <p>Empty text, or text without known tokens, is run through the model as the wrapped
   * classification and separator tokens rather than returning a zero vector.</p>
   */
  @Override
  public float[] embed(final CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    requireOpen();
    final long[] ids = vocabulary.encode(text, maxLength);
    final int width = padding == PaddingStrategy.MAX_LENGTH ? maxLength : ids.length;
    try {
      return run(new long[][] {ids}, width, dimension)[0];
    } catch (final IllegalStateException e) {
      throw new EmbeddingException(INFERENCE_FAILED, e);
    }
  }

  /**
   * {@inheritDoc}
   *
   * <p>The texts are tokenized up front and batched by the padding strategy, so that no inference
   * exceeds {@value BatchPlanner#MAX_BATCH_TOKEN_POSITIONS} token positions; a single text whose
   * encoding is wider runs alone. Padded positions have an attention mask of {@code 0}, so vector
   * {@code i} matches what {@link #embed(CharSequence)} returns for text {@code i} up to
   * floating-point rounding, provided the model honors the attention mask.</p>
   */
  @Override
  public float[][] embedAll(final List<? extends CharSequence> texts) {
    ParamChecks.requireNonNullArg(texts, "texts");
    final CharSequence[] checked = new CharSequence[texts.size()];
    for (int i = 0; i < checked.length; i++) {
      checked[i] = texts.get(i);
      if (checked[i] == null) {
        throw new IllegalArgumentException("texts[" + i + "] must not be null");
      }
    }
    requireOpen();
    final long[][] encoded = new long[checked.length][];
    final int[] lengths = new int[checked.length];
    for (int i = 0; i < checked.length; i++) {
      encoded[i] = vocabulary.encode(checked[i], maxLength);
      lengths[i] = encoded[i].length;
    }
    final float[][] vectors = new float[checked.length][];
    try {
      for (final BatchPlanner.Batch batch : BatchPlanner.plan(lengths, padding, maxLength)) {
        final long[][] rows = new long[batch.indices().length][];
        for (int b = 0; b < rows.length; b++) {
          rows[b] = encoded[batch.indices()[b]];
        }
        final float[][] batchVectors = run(rows, batch.width(), dimension);
        for (int b = 0; b < rows.length; b++) {
          vectors[batch.indices()[b]] = batchVectors[b];
        }
      }
    } catch (final IllegalStateException e) {
      throw new EmbeddingException(INFERENCE_FAILED, e);
    }
    return vectors;
  }

  /**
   * {@inheritDoc}
   *
   * <p>Read from the declared output shape of the model, or from one inference when the model
   * was opened if the model declares the hidden dimension dynamically.</p>
   */
  @Override
  public int dimension() {
    return dimension;
  }

  /**
   * {@return the padding strategy in use, never {@link PaddingStrategy#AUTO}}
   */
  PaddingStrategy padding() {
    return padding;
  }

  /**
   * Frees every infer request, the compiled model and the core. Calling it more than once has no
   * further effect.
   */
  @Override
  public void close() {
    if (!closed.compareAndSet(false, true)) {
      return;
    }
    freeRequests();
    library.freeCompiledModel(compiledModel);
    library.freeCore(core);
  }

  /**
   * Frees every infer request created so far.
   */
  private void freeRequests() {
    idleRequests.clear();
    synchronized (requests) {
      for (final MemorySegment request : requests) {
        library.freeInferRequest(request);
      }
      requests.clear();
    }
  }

  /**
   * Checks that this embedder is open.
   *
   * @throws IllegalStateException Thrown if this embedder is closed.
   */
  private void requireOpen() {
    if (closed.get()) {
      throw new IllegalStateException("The embedder is closed");
    }
  }

  /**
   * Runs one inference with an infer request from the pool.
   *
   * @param rows The token ids of every input, each at most {@code width} long.
   * @param width The row width; shorter rows are padded.
   * @param expectedDimension The expected vector length, or {@code 0} if it is not yet known.
   * @return One sentence vector per row.
   * @throws IllegalStateException Thrown if an OpenVINO call fails or the output has an
   *     unexpected shape or element type.
   */
  private float[][] run(final long[][] rows, final int width, final int expectedDimension) {
    MemorySegment request = idleRequests.pollFirst();
    if (request == null) {
      request = library.createInferRequest(compiledModel);
      synchronized (requests) {
        requests.add(request);
      }
    }
    try {
      return infer(request, rows, width, expectedDimension);
    } finally {
      idleRequests.offerFirst(request);
    }
  }

  /**
   * Fills the inputs, runs the inference and reads the sentence vectors.
   *
   * @param request The infer request, used by this thread only.
   * @param rows The token ids of every input.
   * @param width The row width.
   * @param expectedDimension The expected vector length, or {@code 0} if it is not yet known.
   * @return One sentence vector per row.
   * @throws IllegalStateException Thrown if an OpenVINO call fails or the output has an
   *     unexpected shape or element type.
   */
  private float[][] infer(final MemorySegment request, final long[][] rows, final int width,
      final int expectedDimension) {
    final long[][] masks = new long[rows.length][width];
    for (int r = 0; r < rows.length; r++) {
      Arrays.fill(masks[r], 0, rows[r].length, 1L);
    }
    for (int input = 0; input < inputRoles.length; input++) {
      final MemorySegment tensor = library.createTensor(inputTypes[input], rows.length, width);
      try {
        final ValueLayout layout = inputTypes[input] == OpenVinoLibrary.ELEMENT_I64
            ? ValueLayout.JAVA_LONG : ValueLayout.JAVA_INT;
        final MemorySegment data = library.tensorData(tensor,
            (long) rows.length * width * layout.byteSize());
        fill(data, layout, inputRoles[input], rows, masks, width);
        library.setInputTensor(request, input, tensor);
      } finally {
        library.freeTensor(tensor);
      }
    }
    library.infer(request);
    final MemorySegment tensor = library.outputTensor(request, output.index());
    try {
      final long[] shape = library.tensorShape(tensor);
      final int vectorLength = checkShape(shape, rows.length, width, expectedDimension);
      final FloatFormat format = FloatFormat.ofCode(library.tensorElementType(tensor));
      if (format == null) {
        throw new IllegalStateException("The output " + output.name()
            + " is not of element type F32, F16 or BF16");
      }
      long elements = 1;
      for (final long dimensionSize : shape) {
        elements *= dimensionSize;
      }
      final MemorySegment data = library.tensorData(tensor, elements * format.byteSize());
      final float[][] vectors = new float[rows.length][];
      for (int r = 0; r < rows.length; r++) {
        vectors[r] = pooledOutput
            ? VectorMath.copy(data, format, (long) r * vectorLength, vectorLength)
            : VectorMath.pool(pooling, data, format, (long) r * width * vectorLength,
                vectorLength, masks[r]);
        if (normalize) {
          VectorMath.normalize(vectors[r]);
        }
      }
      return vectors;
    } finally {
      library.freeTensor(tensor);
    }
  }

  /**
   * Writes the values of one input into its tensor.
   *
   * @param data The tensor data, {@code rows.length * width} elements.
   * @param layout The element layout, {@code long} or {@code int}.
   * @param role The index of the input name in {@link #INPUT_NAMES}.
   * @param rows The token ids of every input.
   * @param masks The attention mask of every input.
   * @param width The row width.
   */
  private void fill(final MemorySegment data, final ValueLayout layout, final int role,
      final long[][] rows, final long[][] masks, final int width) {
    // The tensor memory is not initialized, so token types and padding are written as well.
    data.fill((byte) 0);
    if (role != IDS_ROLE && role != MASK_ROLE) {
      return;
    }
    for (int r = 0; r < rows.length; r++) {
      final long rowStart = (long) r * width;
      for (int t = 0; t < width; t++) {
        final long value;
        if (role == MASK_ROLE) {
          value = masks[r][t];
        } else {
          value = t < rows[r].length ? rows[r][t] : padTokenId;
        }
        if (layout == ValueLayout.JAVA_LONG) {
          data.setAtIndex(ValueLayout.JAVA_LONG, rowStart + t, value);
        } else {
          data.setAtIndex(ValueLayout.JAVA_INT, rowStart + t, Math.toIntExact(value));
        }
      }
    }
  }

  /**
   * Checks the shape of the output tensor.
   *
   * @param shape The shape.
   * @param rows The number of inputs.
   * @param width The row width.
   * @param expectedDimension The expected vector length, or {@code 0} if it is not yet known.
   * @return The vector length.
   * @throws IllegalStateException Thrown if the shape does not match.
   */
  private int checkShape(final long[] shape, final int rows, final int width,
      final int expectedDimension) {
    final boolean matches = shape.length == output.rank() && shape[0] == rows
        && (pooledOutput || shape[1] == width)
        && shape[shape.length - 1] > 0 && shape[shape.length - 1] <= Integer.MAX_VALUE
        && (expectedDimension == 0 || shape[shape.length - 1] == expectedDimension);
    if (!matches) {
      throw new IllegalStateException("The output " + output.name() + " has shape "
          + Arrays.toString(shape) + " for " + rows + " inputs of " + width + " tokens");
    }
    return (int) shape[shape.length - 1];
  }
}
