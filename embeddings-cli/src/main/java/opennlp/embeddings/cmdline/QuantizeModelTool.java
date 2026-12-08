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
package opennlp.embeddings.cmdline;

import java.io.IOException;
import java.util.Locale;

import opennlp.embeddings.ModelQuantizer;
import opennlp.tools.cmdline.ArgumentParser;
import opennlp.tools.cmdline.BasicCmdLineTool;
import opennlp.tools.cmdline.TerminateToolException;
import opennlp.tools.util.InvalidFormatException;

/**
 * Quantizes a static embedding model directory's matrix to 2 to 4 bits per dimension through
 * {@link ModelQuantizer}, writing {@code model.quantized} next to the {@code model.safetensors},
 * and prints three lines: the row count, dimension and bit width; the two file sizes and their
 * ratio; and the mean cosine between original and reconstructed rows, measured on the written
 * file. Delete {@code model.safetensors} before loading the quantized deployment; a model
 * directory containing both matrix files is rejected. A malformed source or an invalid argument
 * ends the tool with exit code 1, a failed read or write with -1.
 *
 * @since 3.0.0
 */
public class QuantizeModelTool extends BasicCmdLineTool {

  /** Command-line parameters accepted by this tool. */
  interface Params extends QuantizeModelParams {
  }

  /** {@inheritDoc} */
  @Override
  public String getShortDescription() {
    return "Quantizes a static embedding model directory's matrix to 2 to 4 bits per dimension";
  }

  /**
   * {@inheritDoc}
   *
   * <p>The usage line names the {@code opennlp-embeddings} launcher that runs this tool.</p>
   */
  @Override
  public String getHelp() {
    return "Usage: " + CLI.CMD + " " + getName() + " " + ArgumentParser.createUsage(Params.class);
  }

  /** {@inheritDoc} */
  @Override
  public void run(String[] args) {
    final Params params = validateAndParseParams(args, Params.class);
    final ModelQuantizer.Result result;
    try {
      result = ModelQuantizer.quantize(params.getModelDir().toPath(), params.getBits(),
          params.getSeed());
    } catch (IllegalArgumentException | InvalidFormatException e) {
      throw new TerminateToolException(1, e.getMessage(), e);
    } catch (IOException e) {
      throw new TerminateToolException(-1,
          "IO error while quantizing " + params.getModelDir() + ": " + e.getMessage(), e);
    }
    System.out.println("Quantized " + result.rowCount() + " rows of dimension "
        + result.dimension() + " to " + result.bits() + " bits"
        + (result.hasWeights() ? ", including the per-token weights" : ""));
    final boolean smaller = result.quantizedBytes() <= result.safetensorsBytes();
    System.out.println(String.format(Locale.ROOT,
        "Size: %,d bytes safetensors, %,d bytes quantized (%.1fx %s)",
        result.safetensorsBytes(), result.quantizedBytes(),
        smaller ? result.safetensorsBytes() / (double) result.quantizedBytes()
            : result.quantizedBytes() / (double) result.safetensorsBytes(),
        smaller ? "smaller" : "larger"));
    if (Double.isNaN(result.meanCosine())) {
      System.out.println("Verified from disk: every sampled row is zero, so no cosine was "
          + "measured (" + result.sampledRows() + " sampled)");
    } else {
      System.out.println(String.format(Locale.ROOT,
          "Verified from disk: mean cosine %.4f between original and reconstructed rows "
              + "(%d sampled)", result.meanCosine(), result.sampledRows()));
    }
  }
}
