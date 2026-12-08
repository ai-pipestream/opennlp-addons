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

import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.java.Experimental;

/**
 * Quantizes a static embedding model directory in place: reads the matrix and optional
 * per-token weights from the directory's {@code model.safetensors}, quantizes the matrix to the
 * requested bit width (see {@link QuantizedEmbeddingMatrix}), and writes
 * {@code model.quantized} next to it. Delete the safetensors before loading the quantized
 * deployment; a model directory containing both matrix files is ambiguous and is rejected.
 * A Model2Vec {@code mapping} tensor, which points tokens at shared matrix rows, is expanded so
 * the quantized file has one row per token.
 *
 * <p>The written file is verified by reading it back and measuring the mean cosine between the
 * original and reconstructed rows over a deterministic sample, so a completed run reports the
 * reconstruction quality actually on disk.</p>
 *
 * <p>Warning: Experimental new feature; the API might change in a later release.</p>
 *
 * @since 3.0.0
 */
@Experimental
public final class ModelQuantizer {

  // At most this many rows enter the verification sample, evenly strided so it is
  // deterministic and spans the row range.
  private static final int VERIFICATION_SAMPLE_CAP = 1024;

  /** Not instantiable. */
  private ModelQuantizer() {
  }

  /**
   * Statistics for a completed quantization.
   *
   * @param rowCount        The number of matrix rows.
   * @param dimension       The row width.
   * @param bits            The bit width per padded dimension.
   * @param hasWeights      Whether per-token pooling weights were included.
   * @param safetensorsBytes The size of the source safetensors file.
   * @param quantizedBytes  The size of the written quantized file.
   * @param sampledRows     The number of rows in the verification sample.
   * @param meanCosine      The mean cosine between original and reconstructed sampled rows;
   *                        {@code Double.NaN} when every sampled row was zero.
   */
  public record Result(int rowCount, int dimension, int bits, boolean hasWeights,
                       long safetensorsBytes, long quantizedBytes, int sampledRows,
                       double meanCosine) {
  }

  /**
   * Quantizes the model directory's matrix and writes {@code model.quantized}, replacing a
   * {@code model.quantized} that is already there. The source is checked as the loader checks
   * it before anything is written.
   *
   * @param modelDirectory The model directory. Must not be {@code null}, must be a directory,
   *                       and must hold a {@code model.safetensors}.
   * @param bits           The bit width, between {@link QuantizedEmbeddingMatrix#MIN_BITS} and
   *                       {@link QuantizedEmbeddingMatrix#MAX_BITS}.
   * @param seed           The rotation seed; the same matrix, bits, and seed write the same
   *                       file bytes.
   * @return Statistics for the written quantized matrix.
   * @throws IllegalArgumentException Thrown if an argument is invalid.
   * @throws InvalidFormatException Thrown if the directory has no safetensors file, the matrix
   *     has no rows or no columns or holds a non-finite value, the mapping maps no token or
   *     names a row outside the matrix, or the weights are not 1-D, have the wrong length or
   *     hold a non-finite value.
   * @throws IOException Thrown if reading or writing fails.
   */
  public static Result quantize(Path modelDirectory, int bits, long seed) throws IOException {
    ParamChecks.requireNonNullArg(modelDirectory, "modelDirectory");
    if (!Files.isDirectory(modelDirectory)) {
      throw new IllegalArgumentException(
          "Model directory does not exist or is not a directory: " + modelDirectory);
    }
    GaussianQuantizer.requireSupportedBits(bits);
    final Path safetensorsFile = modelDirectory.resolve(ModelFileNames.SAFETENSORS);
    if (!Files.isRegularFile(safetensorsFile)) {
      throw new InvalidFormatException("Model directory " + modelDirectory + " has no "
          + ModelFileNames.SAFETENSORS + " to quantize");
    }
    final SafetensorsFile tensors = SafetensorsFile.read(safetensorsFile);
    final float[] weights = tensors.tensorNames()
        .contains(StaticEmbeddingModel.WEIGHTS_TENSOR_NAME)
        ? StaticEmbeddingModel.readWeights(tensors, safetensorsFile) : null;
    final String matrixName = tensors.singleMatrixTensorName();
    final TensorInfo matrixInfo = tensors.tensorInfo(matrixName);
    final int dimension = matrixInfo.shape()[1];
    if (matrixInfo.shape()[0] < 1 || dimension < 1) {
      throw new InvalidFormatException("Embedding matrix '" + matrixName + "' in "
          + safetensorsFile + " has shape " + Arrays.toString(matrixInfo.shape())
          + "; a quantized matrix needs at least one row and one column");
    }
    final float[] storedMatrix = tensors.readFloats(matrixName);
    StaticEmbeddingModel.requireFiniteMatrix(storedMatrix, dimension, matrixName,
        safetensorsFile);
    // A Model2Vec token mapping shares stored rows between tokens; the quantized file holds one
    // row per token, as the loader expects.
    final int rowCount;
    final float[] matrix;
    if (tensors.tensorNames().contains(StaticEmbeddingModel.MAPPING_TENSOR_NAME)) {
      final int[] mapping = StaticEmbeddingModel.readMapping(tensors, safetensorsFile);
      if (mapping.length == 0) {
        throw new InvalidFormatException("Tensor '" + StaticEmbeddingModel.MAPPING_TENSOR_NAME
            + "' in " + safetensorsFile + " maps no token; a quantized matrix needs at least "
            + "one row");
      }
      StaticEmbeddingModel.requireMappedRowsInRange(mapping, matrixName, matrixInfo.shape()[0],
          safetensorsFile);
      rowCount = mapping.length;
      matrix = expandMappedRows(mapping, storedMatrix, dimension, safetensorsFile);
    } else {
      rowCount = matrixInfo.shape()[0];
      matrix = storedMatrix;
    }
    if (weights != null) {
      if (weights.length != rowCount) {
        throw new InvalidFormatException("Tensor '"
            + StaticEmbeddingModel.WEIGHTS_TENSOR_NAME + "' in " + safetensorsFile + " has "
            + weights.length + " elements but the matrix has " + rowCount + " rows");
      }
      StaticEmbeddingModel.requireFiniteWeights(weights, safetensorsFile);
    }
    final Path quantizedFile = modelDirectory.resolve(ModelFileNames.QUANTIZED);
    QuantizedEmbeddingMatrix.quantize(matrix, rowCount, dimension, bits, seed)
        .withPoolingWeights(weights)
        .write(quantizedFile);
    // Verify what is actually on disk, not the in-memory object.
    final QuantizedEmbeddingMatrix written = QuantizedEmbeddingMatrix.read(quantizedFile);
    final int sampleCount = Math.min(rowCount, VERIFICATION_SAMPLE_CAP);
    int sampled = 0;
    int nonZero = 0;
    double cosineSum = 0;
    for (int sample = 0; sample < sampleCount; sample++) {
      final int row = sampleCount == 1 ? 0
          : (int) ((long) sample * (rowCount - 1) / (sampleCount - 1));
      sampled++;
      final double cosine = cosine(matrix, row * dimension, dimension, written.decodeRow(row));
      if (!Double.isNaN(cosine)) {
        nonZero++;
        cosineSum += cosine;
      }
    }
    return new Result(rowCount, dimension, bits, weights != null,
        Files.size(safetensorsFile), Files.size(quantizedFile), sampled,
        nonZero == 0 ? Double.NaN : cosineSum / nonZero);
  }

  /**
   * Expands a matrix through a token mapping into one row per token.
   *
   * @param mapping         The matrix row of every token, each inside the matrix.
   * @param matrix          The stored matrix, row-major.
   * @param dimension       The matrix's column count.
   * @param safetensorsFile The file, for error messages.
   * @return The expanded matrix, row-major, {@code mapping.length} by {@code dimension}.
   * @throws InvalidFormatException Thrown if the expanded matrix does not fit a Java array.
   */
  private static float[] expandMappedRows(int[] mapping, float[] matrix, int dimension,
                                          Path safetensorsFile) throws InvalidFormatException {
    if ((long) mapping.length * dimension > Integer.MAX_VALUE - 8) {
      throw new InvalidFormatException("Tensor '" + StaticEmbeddingModel.MAPPING_TENSOR_NAME
          + "' in " + safetensorsFile + " expands to " + mapping.length + " rows of dimension "
          + dimension + ", more than a Java array can hold");
    }
    final float[] rows = new float[mapping.length * dimension];
    for (int token = 0; token < mapping.length; token++) {
      System.arraycopy(matrix, mapping[token] * dimension, rows, token * dimension, dimension);
    }
    return rows;
  }

  /**
   * {@return the cosine between a matrix row and its reconstruction, or {@code Double.NaN} when
   * either has no direction} Also the shared fidelity measure of this package's tests.
   *
   * @param matrix    The flat row-major matrix.
   * @param base      The row's first index.
   * @param dimension The row width.
   * @param decoded   The reconstructed row.
   */
  static double cosine(float[] matrix, int base, int dimension, float[] decoded) {
    double dot = 0;
    double normASquared = 0;
    double normBSquared = 0;
    for (int d = 0; d < dimension; d++) {
      dot += (double) matrix[base + d] * decoded[d];
      normASquared += (double) matrix[base + d] * matrix[base + d];
      normBSquared += (double) decoded[d] * decoded[d];
    }
    final double denominator = Math.sqrt(normASquared) * Math.sqrt(normBSquared);
    if (denominator == 0) {
      return Double.NaN;
    }
    return Math.max(-1.0, Math.min(1.0, dot / denominator));
  }
}
