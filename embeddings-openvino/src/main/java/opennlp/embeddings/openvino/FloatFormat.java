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

/**
 * The floating-point element types of an OpenVINO output tensor that this module reads. The
 * codes are the values of {@code ov_element_type_e} in the C API of OpenVINO 2025.1 and later.
 */
enum FloatFormat {

  /** IEEE 754 binary32, {@code F32}. */
  F32(4) {
    @Override
    float get(final MemorySegment data, final long index) {
      return data.getAtIndex(ValueLayout.JAVA_FLOAT, index);
    }
  },

  /** IEEE 754 binary16, {@code F16}. */
  F16(3) {
    @Override
    float get(final MemorySegment data, final long index) {
      return Float.float16ToFloat(data.getAtIndex(ValueLayout.JAVA_SHORT, index));
    }
  },

  /** The upper half of a binary32 value, {@code BF16}. */
  BF16(2) {
    @Override
    float get(final MemorySegment data, final long index) {
      final int bits = data.getAtIndex(ValueLayout.JAVA_SHORT, index) & 0xFFFF;
      return Float.intBitsToFloat(bits << Short.SIZE);
    }
  };

  private final int code;

  /**
   * @param code The {@code ov_element_type_e} value of the format.
   */
  FloatFormat(final int code) {
    this.code = code;
  }

  /**
   * {@return the {@code ov_element_type_e} value of this format}
   */
  int code() {
    return code;
  }

  /**
   * {@return the size of one element in bytes}
   */
  int byteSize() {
    return this == F32 ? Float.BYTES : Short.BYTES;
  }

  /**
   * Reads one element.
   *
   * @param data The tensor data.
   * @param index The index of the element, counted in elements.
   * @return The element as a {@code float}.
   */
  abstract float get(MemorySegment data, long index);

  /**
   * Finds the format of an OpenVINO element type.
   *
   * @param code An {@code ov_element_type_e} value.
   * @return The format, or {@code null} if the element type is not a floating-point type this
   *     module reads.
   */
  static FloatFormat ofCode(final int code) {
    for (final FloatFormat format : values()) {
      if (format.code == code) {
        return format;
      }
    }
    return null;
  }
}
