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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

class VectorMathTest {

  /** Two inputs of three tokens with a hidden size of two, as a [batch, tokens, hidden] output. */
  private static final float[] HIDDEN = {
      1f, 2f, 3f, 4f, 5f, 6f,
      -1f, 0.5f, 7f, -2f, 100f, 100f};

  @Test
  void meanPoolingAveragesTheMaskedPositions() {
    final MemorySegment data = MemorySegment.ofArray(HIDDEN);
    assertArrayEquals(new float[] {3f, 4f},
        VectorMath.pool(Pooling.MEAN, data, FloatFormat.F32, 0, 2, new long[] {1, 1, 1}));
    // The padded third position of the second input is masked out.
    assertArrayEquals(new float[] {3f, -0.75f},
        VectorMath.pool(Pooling.MEAN, data, FloatFormat.F32, 6, 2, new long[] {1, 1, 0}));
  }

  @Test
  void meanPoolingOfAnAllZeroMaskIsZero() {
    assertArrayEquals(new float[] {0f, 0f}, VectorMath.pool(Pooling.MEAN,
        MemorySegment.ofArray(HIDDEN), FloatFormat.F32, 0, 2, new long[] {0, 0, 0}));
  }

  @Test
  void meanPoolingSumsInDouble() {
    // In float, 16777216 + 1 + 1 is 16777216, so a float sum would give 5592405.33.
    final float[] hidden = {16777216f, 1f, 1f};
    assertArrayEquals(new float[] {5592406f}, VectorMath.pool(Pooling.MEAN,
        MemorySegment.ofArray(hidden), FloatFormat.F32, 0, 1, new long[] {1, 1, 1}));
  }

  @Test
  void clsPoolingTakesTheFirstToken() {
    assertArrayEquals(new float[] {-1f, 0.5f}, VectorMath.pool(Pooling.CLS,
        MemorySegment.ofArray(HIDDEN), FloatFormat.F32, 6, 2, new long[] {1, 1, 0}));
  }

  @Test
  void copyReadsOneRowOfAPooledOutput() {
    assertArrayEquals(new float[] {7f, -2f},
        VectorMath.copy(MemorySegment.ofArray(HIDDEN), FloatFormat.F32, 8, 2));
  }

  @Test
  void halfPrecisionFormatsAreWidened() {
    final short[] f16 = {Float.floatToFloat16(1.5f), Float.floatToFloat16(-0.25f)};
    assertArrayEquals(new float[] {1.5f, -0.25f},
        VectorMath.copy(MemorySegment.ofArray(f16), FloatFormat.F16, 0, 2));
    // bfloat16 keeps the upper 16 bits of a float: 0x3FC0 is 1.5 and 0xBE80 is -0.25.
    final short[] bf16 = {(short) 0x3FC0, (short) 0xBE80};
    assertArrayEquals(new float[] {1.5f, -0.25f},
        VectorMath.copy(MemorySegment.ofArray(bf16), FloatFormat.BF16, 0, 2));
  }

  @Test
  void normalizeScalesToUnitLength() {
    final float[] vector = {3f, 4f};
    VectorMath.normalize(vector);
    assertArrayEquals(new float[] {0.6f, 0.8f}, vector, 1e-7f);
  }

  @Test
  void normalizeLeavesAZeroVectorZero() {
    final float[] vector = {0f, 0f, 0f};
    VectorMath.normalize(vector);
    assertArrayEquals(new float[] {0f, 0f, 0f}, vector);
  }

  @Test
  void normalizeDividesATinyVectorByTheFloor() {
    // The norm 1e-20 is below the floor, so the vector is divided by 1e-12, not scaled up.
    final float[] vector = {1e-20f};
    VectorMath.normalize(vector);
    assertEquals(1e-8f, vector[0], 1e-14f);
  }

  @ParameterizedTest
  @EnumSource(FloatFormat.class)
  void everyFormatIsFoundByItsCode(final FloatFormat format) {
    assertEquals(format, FloatFormat.ofCode(format.code()));
  }

  @Test
  void integerElementTypesAreNotFloatFormats() {
    assertNull(FloatFormat.ofCode(OpenVinoLibrary.ELEMENT_I64));
    assertNull(FloatFormat.ofCode(OpenVinoLibrary.ELEMENT_I32));
  }
}
