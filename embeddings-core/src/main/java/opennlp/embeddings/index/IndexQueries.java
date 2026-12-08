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
package opennlp.embeddings.index;

import java.util.HexFormat;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * The argument checks shared by the index implementations and their hits.
 */
final class IndexQueries {

  private static final String ID = "id";
  private static final HexFormat UPPER_CASE_HEX = HexFormat.of().withUpperCase();

  /** Not instantiable. */
  private IndexQueries() {
  }

  /**
   * Validates an indexed id. The rules keep every id writable as one line of the UTF-8 ids file.
   *
   * @param id The id. Must not be {@code null} or blank, and must not contain a carriage return,
   *           a line feed, or a surrogate that is not part of a pair.
   * @return The id.
   * @throws IllegalArgumentException Thrown if {@code id} is invalid.
   */
  static String checkedId(String id) {
    ParamChecks.requireNonBlank(id, ID);
    if (id.indexOf('\n') >= 0 || id.indexOf('\r') >= 0) {
      throw new IllegalArgumentException(ID + " must not contain a carriage return or line feed");
    }
    for (int i = 0; i < id.length(); ) {
      final int codePoint = id.codePointAt(i);
      if (StringUtil.isUnpairedSurrogate(codePoint)) {
        throw new IllegalArgumentException(ID + " must not contain an unpaired surrogate, found U+"
            + UPPER_CASE_HEX.toHexDigits((char) codePoint) + " at index " + i);
      }
      i += Character.charCount(codePoint);
    }
    return id;
  }

  /**
   * Validates a query and returns its L2 norm.
   *
   * @param query     The query vector.
   * @param k         The requested result count.
   * @param dimension The index's dimension.
   * @return The query's L2 norm.
   * @throws IllegalArgumentException Thrown if {@code query} is {@code null}, has the wrong
   *     length, or contains a non-finite value, or {@code k} is less than 1.
   */
  static double checkedQueryNorm(float[] query, int k, int dimension) {
    ParamChecks.requireNonNullArg(query, "query");
    if (query.length != dimension) {
      throw new IllegalArgumentException("query has length " + query.length
          + " but this index has dimension " + dimension);
    }
    ParamChecks.requirePositive(k, "k");
    double sumOfSquares = 0;
    for (int dimensionIndex = 0; dimensionIndex < query.length; dimensionIndex++) {
      final float value = query[dimensionIndex];
      if (!Float.isFinite(value)) {
        throw new IllegalArgumentException("query has a non-finite value at dimension "
            + dimensionIndex + ": " + value);
      }
      sumOfSquares += (double) value * value;
    }
    return Math.sqrt(sumOfSquares);
  }

  /**
   * Divides a dot product by the product of its vector norms and bounds rounding error to the
   * cosine range.
   *
   * @param dot The dot product.
   * @param normProduct The product of the two nonzero vector norms.
   * @return The cosine similarity in {@code [-1, 1]}.
   */
  static double cosine(double dot, double normProduct) {
    final double score = dot / normProduct;
    return Math.max(-1.0, Math.min(1.0, score));
  }
}
