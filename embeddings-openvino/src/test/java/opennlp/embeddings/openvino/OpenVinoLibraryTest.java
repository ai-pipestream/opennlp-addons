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

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledOnOs;
import org.junit.jupiter.api.condition.OS;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import static opennlp.embeddings.openvino.FakeOpenVino.DYNAMIC;
import static opennlp.embeddings.openvino.FakeOpenVino.port;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OpenVinoLibraryTest {

  private final FakeOpenVino fake = new FakeOpenVino(
      List.of(port("input_ids", FakeOpenVino.I64, DYNAMIC, DYNAMIC),
          port("attention_mask", FakeOpenVino.I32, 1, 128)),
      List.of(port("last_hidden_state", FakeOpenVino.F32, DYNAMIC, DYNAMIC, 384),
          new FakeOpenVino.PortSpec("any_rank", FakeOpenVino.F16, null),
          port("scalar", FakeOpenVino.F32),
          port("pooled", FakeOpenVino.BF16, 2, DYNAMIC)));

  @AfterEach
  void nothingLeaksAndNoHandleIsMisused() {
    fake.verifyAndClose();
  }

  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {
      "0|OK",
      "-1|GENERAL_ERROR",
      "-5|NOT_FOUND",
      "-14|INVALID_C_PARAM",
      "-17|UNKNOW_EXCEPTION",
      "-18|unknown status",
      "3|unknown status"})
  void failuresNameTheFunctionAndTheStatus(final int status, final String name) {
    assertEquals("ov_infer_request_infer failed with status " + status + " (" + name + ")",
        OpenVinoLibrary.failure("ov_infer_request_infer", status, ""));
  }

  @Test
  void failuresAppendTheLastErrorMessage() {
    assertEquals("ov_core_create failed with status -1 (GENERAL_ERROR): no plugins",
        OpenVinoLibrary.failure("ov_core_create", -1, "no plugins"));
  }

  @Test
  void aFileThatIsNotALibraryCannotBeLoaded(@TempDir final Path dir) throws IOException {
    final Path file = Files.writeString(dir.resolve(System.mapLibraryName("openvino_c")), "text");
    final IOException e = assertThrows(IOException.class, () -> OpenVinoLibrary.load(file));
    assertTrue(e.getMessage().startsWith("Cannot load the native library " + file + ": "),
        e.getMessage());
  }

  @Test
  void bindingNamesAMissingFunction() {
    fake.remove("ov_infer_request_infer");
    final IOException e = assertThrows(IOException.class, fake::library);
    assertEquals("The OpenVINO C library fake-openvino has no function ov_infer_request_infer",
        e.getMessage());
  }

  @Test
  void aFailedCallCarriesTheTrimmedOpenVinoMessage() throws IOException {
    final OpenVinoLibrary library = fake.library();
    fake.fail("ov_core_create", FakeOpenVino.GENERAL_ERROR, " Failed to create plugin: no devices\n");
    final IllegalStateException e = assertThrows(IllegalStateException.class, library::createCore);
    assertEquals("ov_core_create failed with status -1 (GENERAL_ERROR): Failed to create plugin: "
        + "no devices", e.getMessage());
  }

  @Test
  void aFailedCallWithoutAnyMessageNamesTheStatusOnly() throws IOException {
    final OpenVinoLibrary library = fake.library();
    fake.fail("ov_core_create", FakeOpenVino.GENERAL_ERROR, null);
    final IllegalStateException e = assertThrows(IllegalStateException.class, library::createCore);
    assertEquals("ov_core_create failed with status -1 (GENERAL_ERROR)", e.getMessage());
  }

  @ParameterizedTest
  @CsvSource({"-1, GENERAL_ERROR", "-2, NOT_IMPLEMENTED", "-8, REQUEST_BUSY",
      "-13, INFER_CANCELLED", "-17, UNKNOW_EXCEPTION"})
  void aStatusMappedFromAnOpenVinoExceptionCarriesItsMessage(final int status,
      final String name) throws IOException {
    final OpenVinoLibrary library = fake.library();
    fake.fail("ov_infer_request_infer", status, "Infer request failed");
    final IllegalStateException e = assertThrows(IllegalStateException.class,
        () -> library.infer(MemorySegment.NULL));
    assertEquals("ov_infer_request_infer failed with status " + status + " (" + name
        + "): Infer request failed", e.getMessage());
  }

  @ParameterizedTest
  @CsvSource({"-3, NETWORK_NOT_LOADED", "-5, NOT_FOUND", "-6, OUT_OF_BOUNDS",
      "-14, INVALID_C_PARAM", "-16, NOT_IMPLEMENT_C_METHOD", "-18, unknown status",
      "1, unknown status"})
  void aStatusThatSetsNoMessageDoesNotCarryAnOlderOne(final int status, final String name)
      throws IOException {
    final OpenVinoLibrary library = fake.library();
    // The last error message of OpenVINO is that of the process and stays until a core is freed.
    fake.lastError("Device with \"NPU\" name is not registered in the OpenVINO Runtime");
    fake.fail("ov_infer_request_infer", status, null);
    final IllegalStateException e = assertThrows(IllegalStateException.class,
        () -> library.infer(MemorySegment.NULL));
    assertEquals("ov_infer_request_infer failed with status " + status + " (" + name + ")",
        e.getMessage());
  }

  @Test
  void portsDescribeTheNameTypeRankAndLastDimension() throws IOException {
    final OpenVinoLibrary library = fake.library();
    final MemorySegment core = library.createCore();
    final MemorySegment model = library.compileModel(core, Path.of("model.xml"), "CPU", null);
    assertEquals(List.of(new OpenVinoLibrary.Port(0, "input_ids", FakeOpenVino.I64, 2, -1),
        new OpenVinoLibrary.Port(1, "attention_mask", FakeOpenVino.I32, 2, 128)),
        library.inputs(model));
    assertEquals(List.of(new OpenVinoLibrary.Port(0, "last_hidden_state", FakeOpenVino.F32, 3, 384),
        new OpenVinoLibrary.Port(1, "any_rank", FakeOpenVino.F16, -1, -1),
        new OpenVinoLibrary.Port(2, "scalar", FakeOpenVino.F32, 0, -1),
        new OpenVinoLibrary.Port(3, "pooled", FakeOpenVino.BF16, 2, -1)),
        library.outputs(model));
    library.freeCompiledModel(model);
    library.freeCore(core);
  }

  @Test
  void aFailedPortQueryFreesThePort() throws IOException {
    final OpenVinoLibrary library = fake.library();
    final MemorySegment core = library.createCore();
    final MemorySegment model = library.compileModel(core, Path.of("model.xml"), "CPU", null);
    fake.fail("ov_port_get_partial_shape", FakeOpenVino.GENERAL_ERROR, "no shape");
    final IllegalStateException e =
        assertThrows(IllegalStateException.class, () -> library.outputs(model));
    assertEquals("ov_port_get_partial_shape failed with status -1 (GENERAL_ERROR): no shape",
        e.getMessage());
    library.freeCompiledModel(model);
    library.freeCore(core);
  }

  @Test
  void compilingPassesThePathAndTheDevice() throws IOException {
    final OpenVinoLibrary library = fake.library();
    final MemorySegment core = library.createCore();
    library.freeCompiledModel(
        library.compileModel(core, Path.of("models", "modèle-ü.xml"), "GPU.1", null));
    library.freeCore(core);
    assertEquals(List.of(new FakeOpenVino.Compiled(Path.of("models", "modèle-ü.xml").toString(),
        "GPU.1", Map.of())), fake.compiled());
  }

  @Test
  @DisabledOnOs(value = OS.MAC, architectures = "aarch64",
      disabledReason = "the fake reads variadic arguments as named ones")
  void compilingPassesTheInferencePrecisionAsAProperty() throws IOException {
    final OpenVinoLibrary library = fake.library();
    final MemorySegment core = library.createCore();
    library.freeCompiledModel(library.compileModel(core, Path.of("model.onnx"), "CPU", "f32"));
    library.freeCore(core);
    assertEquals(Map.of(OpenVinoLibrary.INFERENCE_PRECISION_HINT, "f32"),
        fake.compiled().get(0).properties());
  }

  @Test
  void tensorsKeepTheirShapeTypeAndData() throws IOException {
    final OpenVinoLibrary library = fake.library();
    final MemorySegment tensor = library.createTensor(FakeOpenVino.I32, 2, 3);
    assertArrayEquals(new long[] {2, 3}, library.tensorShape(tensor));
    assertEquals(FakeOpenVino.I32, library.tensorElementType(tensor));
    library.tensorData(tensor, 6 * Integer.BYTES).setAtIndex(ValueLayout.JAVA_INT, 5, 42);
    assertEquals(42, library.tensorData(tensor, 6 * Integer.BYTES)
        .getAtIndex(ValueLayout.JAVA_INT, 5));
    library.freeTensor(tensor);
  }

  @Test
  void aFailedTensorCreationFreesItsShape() throws IOException {
    final OpenVinoLibrary library = fake.library();
    fake.fail("ov_tensor_create", FakeOpenVino.GENERAL_ERROR, "out of memory");
    final IllegalStateException e = assertThrows(IllegalStateException.class,
        () -> library.createTensor(FakeOpenVino.I64, 1, 2));
    assertEquals("ov_tensor_create failed with status -1 (GENERAL_ERROR): out of memory",
        e.getMessage());
    assertEquals(0, e.getSuppressed().length);
  }

  @Test
  void aLibraryThatNumbersElementTypesAsOpenVino2025Point0IsRefused() {
    final FakeOpenVino legacy =
        new FakeOpenVino(List.of(), List.of(), FakeOpenVino.LEGACY_ELEMENT_SIZES);
    try {
      final IOException e = assertThrows(IOException.class, legacy::library);
      assertEquals("The OpenVINO C library fake-openvino does not number its element types as "
          + "OpenVINO 2025.1 and later do, which this add-on needs: I64 (code 10) has 4 bytes "
          + "instead of 8", e.getMessage());
    } finally {
      legacy.verifyAndClose();
    }
  }

  @Test
  void anUnknownElementTypeIsRefused() {
    final Map<Integer, Integer> sizes = new HashMap<>(FakeOpenVino.ELEMENT_SIZES);
    sizes.remove(FakeOpenVino.BF16);
    final FakeOpenVino partial = new FakeOpenVino(List.of(), List.of(), sizes);
    try {
      final IOException e = assertThrows(IOException.class, partial::library);
      assertEquals("The OpenVINO C library fake-openvino does not number its element types as "
          + "OpenVINO 2025.1 and later do, which this add-on needs: BF16 (code 2) is unknown: "
          + "ov_tensor_create failed with status -14 (INVALID_C_PARAM)", e.getMessage());
    } finally {
      partial.verifyAndClose();
    }
  }

  @Test
  void tensorDataIsNeverLargerThanTheTensor() throws IOException {
    final OpenVinoLibrary library = fake.library();
    final MemorySegment tensor = library.createTensor(FakeOpenVino.I32, 2, 3);
    try {
      final IllegalStateException e = assertThrows(IllegalStateException.class,
          () -> library.tensorData(tensor, 6 * Long.BYTES));
      assertEquals("The tensor holds 24 bytes, but 48 are needed", e.getMessage());
    } finally {
      library.freeTensor(tensor);
    }
  }
}
