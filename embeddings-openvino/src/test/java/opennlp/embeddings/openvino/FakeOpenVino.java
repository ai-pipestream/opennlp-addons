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
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * A stand-in for the OpenVINO C library that runs inside the JVM. Every function that
 * {@link OpenVinoLibrary} binds is an upcall stub into this class, so the bindings and the
 * embedder run end to end without an OpenVINO installation, on x86-64 and AArch64 Linux, Windows
 * and Intel macOS. The variadic {@code ov_core_compile_model_from_file} with a property is read
 * as a function of seven arguments, which holds on those platforms but not on Apple silicon,
 * where variadic arguments are passed on the stack.
 *
 * <p>The model has the ports given to the constructor and computes outputs that a test can
 * predict by hand. The token vector at position {@code t} of a row whose token id there is
 * {@code i} is {@code [i, t, 2, 3, ...]}, so mean pooling gives the mean id and the mean position
 * of the attended tokens. A {@code [batch, hidden]} output holds {@code [n, s, 2, 3, ...]}, where
 * {@code n} is the number of attended tokens of the row and {@code s} the sum of their ids. A
 * token is attended if the model has no {@code attention_mask} input or its mask value is
 * {@code 1}.</p>
 *
 * <p>As in OpenVINO, a failing call sets the last error message of the process only if the
 * failure carries one, and freeing a core clears it. Handles that were freed or never created
 * are recorded as {@link #violations()} instead of crashing the JVM, every allocation is counted
 * so that a test can check that nothing leaks, and an infer request entered by two threads at
 * once is a violation.</p>
 */
final class FakeOpenVino implements AutoCloseable {

  /** The {@code ov_element_type_e} codes of OpenVINO 2025.1 and later. */
  static final int BOOLEAN = 1;
  static final int BF16 = 2;
  static final int F16 = 3;
  static final int F32 = 4;
  static final int I32 = 9;
  static final int I64 = 10;

  /** A dynamic dimension in a port shape. */
  static final long DYNAMIC = -1;

  /** The status of a successful call. */
  static final int OK = 0;
  static final int GENERAL_ERROR = -1;
  static final int REQUEST_BUSY = -8;
  static final int INVALID_C_PARAM = -14;
  static final int UNKNOWN_C_ERROR = -15;

  /** The element sizes of OpenVINO 2025.1 and later, by {@code ov_element_type_e} code. */
  static final Map<Integer, Integer> ELEMENT_SIZES =
      Map.of(BOOLEAN, 1, BF16, 2, F16, 2, F32, 4, 5, 8, 7, 1, 8, 2, I32, 4, I64, 8);

  /**
   * The element sizes of OpenVINO 2025.0 and earlier, whose codes start with {@code UNDEFINED}
   * and {@code DYNAMIC}, so that every code from {@code BOOLEAN} on is one higher.
   */
  static final Map<Integer, Integer> LEGACY_ELEMENT_SIZES =
      Map.of(2, 1, 3, 2, 4, 2, 5, 4, 6, 8, 8, 1, 9, 2, 10, 4, 11, 8);

  /** The model file the tests open, which the fake does not read. */
  static final Path MODEL = Path.of("model.onnx");

  /**
   * The vocabulary of the tests: {@code [PAD]} 0, {@code [UNK]} 1, {@code [CLS]} 2,
   * {@code [SEP]} 3, {@code hello} 4 and {@code world} 5.
   */
  static final WordpieceVocabulary VOCABULARY = new WordpieceVocabulary(Map.of("[PAD]", 0,
      "[UNK]", 1, "[CLS]", 2, "[SEP]", 3, "hello", 4, "world", 5), true);

  private static final StructLayout SHAPE = MemoryLayout.structLayout(
      ValueLayout.JAVA_LONG, ValueLayout.ADDRESS);
  private static final long POINTER = ValueLayout.ADDRESS.byteSize();
  private static final long DIMENSION_BYTES = 2L * Long.BYTES;
  private static final long DATA_GUARD = 64;
  private static final FunctionDescriptor STATUS_OF_ADDRESS =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);
  private static final FunctionDescriptor STATUS_OF_TWO_ADDRESSES =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
  private static final FunctionDescriptor STATUS_OF_ADDRESS_INDEX_ADDRESS =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS);
  private static final FunctionDescriptor VOID_OF_ADDRESS =
      FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

  /**
   * A port of the fake model.
   *
   * @param name The tensor name.
   * @param elementType The {@code ov_element_type_e} code.
   * @param dims The dimensions, {@link #DYNAMIC} for a dynamic one, or {@code null} for a
   *     dynamic rank.
   */
  record PortSpec(String name, int elementType, long[] dims) {
  }

  /**
   * A model compiled by the fake.
   *
   * @param path The model path.
   * @param device The device name.
   * @param properties The properties passed with the call.
   */
  record Compiled(String path, String device, Map<String, String> properties) {
  }

  /**
   * A failure that a function returns instead of doing its work.
   *
   * @param status The status.
   * @param message The message the failure sets, or {@code null} to leave the last one.
   */
  private record Failure(int status, String message) {
  }

  /** A tensor; several handles can refer to one. */
  private record Tensor(int type, long[] shape, MemorySegment data, long byteSize) {
  }

  /** An infer request. */
  private static final class Request {
    private final AtomicBoolean busy = new AtomicBoolean();
    private final Tensor[] inputs;
    private Tensor[] outputs;

    private Request(final int inputCount) {
      this.inputs = new Tensor[inputCount];
    }
  }

  /** A core. */
  private static final class Core {
  }

  /** Thrown inside the fake when a call receives an unknown handle. */
  private static final class Violation extends RuntimeException {
    private static final long serialVersionUID = 1L;
  }

  private final Arena arena = Arena.ofShared();
  private final List<PortSpec> inputs;
  private final List<PortSpec> outputs;
  private final Map<Integer, Integer> elementSizes;
  private final Map<String, MemorySegment> stubs = new HashMap<>();
  private final Set<String> missing = ConcurrentHashMap.newKeySet();
  private final Map<Long, Object> handles = new ConcurrentHashMap<>();
  private final Map<Long, String> strings = new ConcurrentHashMap<>();
  private final Set<Long> arrays = ConcurrentHashMap.newKeySet();
  private final Map<String, Failure> failures = new ConcurrentHashMap<>();
  private final Map<String, AtomicInteger> calls = new ConcurrentHashMap<>();
  private final List<String> violations = new CopyOnWriteArrayList<>();
  private final List<Compiled> compiled = new CopyOnWriteArrayList<>();
  private final List<long[]> inferenceShapes = new CopyOnWriteArrayList<>();
  private volatile Map<String, long[][]> lastInputs = Map.of();
  private volatile String lastError = "";
  private volatile long dynamicHidden = 4;
  private volatile long[] outputShape;
  private volatile int outputType = -1;
  private volatile long inferenceDelayMillis;

  /**
   * Creates a fake whose model has the given ports and whose element codes are those of
   * OpenVINO 2025.1 and later.
   *
   * @param inputs The input ports, in index order.
   * @param outputs The output ports, in index order.
   */
  FakeOpenVino(final List<PortSpec> inputs, final List<PortSpec> outputs) {
    this(inputs, outputs, ELEMENT_SIZES);
  }

  /**
   * @param inputs The input ports, in index order.
   * @param outputs The output ports, in index order.
   * @param elementSizes The size in bytes of every element type code the fake knows.
   */
  FakeOpenVino(final List<PortSpec> inputs, final List<PortSpec> outputs,
      final Map<Integer, Integer> elementSizes) {
    this.inputs = List.copyOf(inputs);
    this.outputs = List.copyOf(outputs);
    this.elementSizes = Map.copyOf(elementSizes);
    stub("ov_core_create", "coreCreate", STATUS_OF_ADDRESS);
    stub("ov_core_free", "coreFree", VOID_OF_ADDRESS);
    stub("ov_core_compile_model_from_file", "compileModel", FunctionDescriptor.of(
        ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
        ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    stub("ov_compiled_model_free", "compiledModelFree", VOID_OF_ADDRESS);
    stub("ov_compiled_model_inputs_size", "inputsSize", STATUS_OF_TWO_ADDRESSES);
    stub("ov_compiled_model_input_by_index", "inputByIndex", STATUS_OF_ADDRESS_INDEX_ADDRESS);
    stub("ov_compiled_model_outputs_size", "outputsSize", STATUS_OF_TWO_ADDRESSES);
    stub("ov_compiled_model_output_by_index", "outputByIndex", STATUS_OF_ADDRESS_INDEX_ADDRESS);
    stub("ov_compiled_model_create_infer_request", "createInferRequest",
        STATUS_OF_TWO_ADDRESSES);
    stub("ov_port_get_any_name", "portName", STATUS_OF_TWO_ADDRESSES);
    stub("ov_port_get_element_type", "portElementType", STATUS_OF_TWO_ADDRESSES);
    stub("ov_port_get_partial_shape", "portPartialShape", STATUS_OF_TWO_ADDRESSES);
    stub("ov_output_const_port_free", "portFree", VOID_OF_ADDRESS);
    stub("ov_partial_shape_free", "partialShapeFree", VOID_OF_ADDRESS);
    stub("ov_shape_create", "shapeCreate", FunctionDescriptor.of(ValueLayout.JAVA_INT,
        ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    stub("ov_shape_free", "shapeFree", STATUS_OF_ADDRESS);
    stub("ov_tensor_create", "tensorCreate", FunctionDescriptor.of(ValueLayout.JAVA_INT,
        ValueLayout.JAVA_INT, SHAPE, ValueLayout.ADDRESS));
    stub("ov_tensor_data", "tensorData", STATUS_OF_TWO_ADDRESSES);
    stub("ov_tensor_get_shape", "tensorShape", STATUS_OF_TWO_ADDRESSES);
    stub("ov_tensor_get_element_type", "tensorElementType", STATUS_OF_TWO_ADDRESSES);
    stub("ov_tensor_get_byte_size", "tensorByteSize", STATUS_OF_TWO_ADDRESSES);
    stub("ov_tensor_free", "tensorFree", VOID_OF_ADDRESS);
    stub("ov_infer_request_set_input_tensor_by_index", "setInputTensor",
        STATUS_OF_ADDRESS_INDEX_ADDRESS);
    stub("ov_infer_request_infer", "infer", STATUS_OF_ADDRESS);
    stub("ov_infer_request_get_output_tensor_by_index", "outputTensor",
        STATUS_OF_ADDRESS_INDEX_ADDRESS);
    stub("ov_infer_request_free", "inferRequestFree", VOID_OF_ADDRESS);
    stub("ov_get_last_err_msg", "lastErrorMessage", FunctionDescriptor.of(ValueLayout.ADDRESS));
    stub("ov_free", "free", VOID_OF_ADDRESS);
  }

  /**
   * {@return a port}
   *
   * @param name The tensor name.
   * @param elementType The {@code ov_element_type_e} code.
   * @param dims The dimensions, {@link #DYNAMIC} for a dynamic one.
   */
  static PortSpec port(final String name, final int elementType, final long... dims) {
    return new PortSpec(name, elementType, dims);
  }

  /**
   * {@return the three inputs of a BERT model, of shape {@code [batch, tokens]}}
   *
   * @param elementType The element type of every input.
   */
  static List<PortSpec> bertInputs(final int elementType) {
    return List.of(port(OpenVinoTextEmbedder.INPUT_IDS, elementType, DYNAMIC, DYNAMIC),
        port(OpenVinoTextEmbedder.ATTENTION_MASK, elementType, DYNAMIC, DYNAMIC),
        port(OpenVinoTextEmbedder.TOKEN_TYPE_IDS, elementType, DYNAMIC, DYNAMIC));
  }

  /**
   * {@return a fake of a BERT model with a {@code [batch, tokens, hidden]} output in F32}
   *
   * @param hidden The hidden size, or {@link #DYNAMIC}.
   */
  static FakeOpenVino bert(final long hidden) {
    return new FakeOpenVino(bertInputs(I64),
        List.of(port("last_hidden_state", F32, DYNAMIC, DYNAMIC, hidden)));
  }

  /**
   * {@return the options of an embedder on the CPU, without an inference precision}
   *
   * @param pooling How token vectors are pooled.
   * @param normalize {@code true} to scale vectors to unit length.
   * @param maxLength The maximum number of tokens per text.
   * @param padding How batches are padded.
   */
  static EmbedderSettings settings(final Pooling pooling, final boolean normalize,
      final int maxLength, final PaddingStrategy padding) {
    return new EmbedderSettings(Path.of("vocab.txt"), true, pooling, normalize, maxLength,
        padding, OpenVinoTextEmbedderProvider.DEFAULT_DEVICE, null, null);
  }

  /**
   * Opens an embedder of {@link #MODEL} with {@link #VOCABULARY} on this fake.
   *
   * @param settings The options.
   * @return The embedder.
   * @throws IOException Thrown if the bindings refuse the fake or the model is rejected.
   */
  OpenVinoTextEmbedder open(final EmbedderSettings settings) throws IOException {
    return OpenVinoTextEmbedder.open(library(), MODEL, VOCABULARY, settings);
  }

  /**
   * Binds {@link OpenVinoLibrary} to this fake.
   *
   * @return The bindings.
   * @throws IOException Thrown if the bindings refuse the fake.
   */
  OpenVinoLibrary library() throws IOException {
    return OpenVinoLibrary.bind(Path.of("fake-openvino"), symbols());
  }

  /**
   * {@return the symbols of the fake, without those removed by {@link #remove(String)}}
   */
  SymbolLookup symbols() {
    return name -> missing.contains(name) ? Optional.empty() : Optional.ofNullable(stubs.get(name));
  }

  /**
   * Removes a function from the symbols.
   *
   * @param symbol The name of the function.
   */
  void remove(final String symbol) {
    missing.add(symbol);
  }

  /**
   * Makes a function fail until {@link #succeed(String)} is called.
   *
   * @param symbol The name of the function.
   * @param status The status it returns.
   * @param message The last error message the failure sets, or {@code null} to keep the last
   *     one, as OpenVINO does for a status it does not map from an exception.
   */
  void fail(final String symbol, final int status, final String message) {
    failures.put(symbol, new Failure(status, message));
  }

  /**
   * Makes a function work again.
   *
   * @param symbol The name of the function.
   */
  void succeed(final String symbol) {
    failures.remove(symbol);
  }

  /**
   * Sets the last error message, as an earlier failure would have.
   *
   * @param message The message.
   */
  void lastError(final String message) {
    this.lastError = message;
  }

  /**
   * Sets the hidden size of an output whose last dimension is dynamic.
   *
   * @param hidden The hidden size.
   */
  void dynamicHidden(final long hidden) {
    this.dynamicHidden = hidden;
  }

  /**
   * Makes every inference produce output tensors of this shape and element type, filled with
   * zeros, instead of the computed ones.
   *
   * @param type The element type code of the outputs.
   * @param shape The shape of the outputs.
   */
  void forceOutput(final int type, final long... shape) {
    this.outputType = type;
    this.outputShape = shape.clone();
  }

  /**
   * Makes every inference sleep, so that concurrent calls overlap.
   *
   * @param millis The time to sleep.
   */
  void inferenceDelay(final long millis) {
    this.inferenceDelayMillis = millis;
  }

  /**
   * {@return how often a function was called}
   *
   * @param symbol The name of the function.
   */
  int calls(final String symbol) {
    final AtomicInteger count = calls.get(symbol);
    return count == null ? 0 : count.get();
  }

  /**
   * {@return the violations recorded so far: calls with unknown handles and concurrent use of
   * one infer request}
   */
  List<String> violations() {
    return List.copyOf(violations);
  }

  /**
   * {@return the handles, strings and arrays allocated by the fake and not freed yet}
   */
  int liveAllocations() {
    return handles.size() + strings.size() + arrays.size();
  }

  /**
   * {@return the models compiled so far}
   */
  List<Compiled> compiled() {
    return List.copyOf(compiled);
  }

  /**
   * {@return the shape {@code [batch, tokens]} of the inputs of every inference so far}
   */
  List<long[]> inferenceShapes() {
    return List.copyOf(inferenceShapes);
  }

  /**
   * {@return the inputs of the last inference by name, one row per batch entry}
   */
  Map<String, long[][]> lastInputs() {
    return lastInputs;
  }

  /**
   * Checks that no handle was misused and that every allocation was freed, then closes the fake.
   */
  void verifyAndClose() {
    try {
      assertEquals(List.of(), violations());
      assertEquals(0, liveAllocations());
    } finally {
      close();
    }
  }

  @Override
  public void close() {
    arena.close();
  }

  private void stub(final String symbol, final String method, final FunctionDescriptor descriptor) {
    try {
      final MethodHandle target = MethodHandles.lookup()
          .findVirtual(FakeOpenVino.class, method, descriptor.toMethodType()).bindTo(this);
      stubs.put(symbol, Linker.nativeLinker().upcallStub(target, descriptor, arena));
    } catch (final ReflectiveOperationException e) {
      throw new IllegalStateException("No method " + method + " for " + symbol, e);
    }
  }

  /** The body of a function that returns a status. */
  private interface Body {
    int run();
  }

  /**
   * Runs a function that returns a status, applying an injected failure first.
   *
   * @param symbol The name of the function.
   * @param body The work of the function.
   * @return The status.
   */
  private int status(final String symbol, final Body body) {
    calls.computeIfAbsent(symbol, s -> new AtomicInteger()).incrementAndGet();
    try {
      final Failure failure = failures.get(symbol);
      if (failure != null) {
        if (failure.message() != null) {
          lastError = failure.message();
        }
        return failure.status();
      }
      return body.run();
    } catch (final Violation e) {
      return INVALID_C_PARAM;
    } catch (final Throwable e) {
      violations.add(symbol + " threw " + e);
      return UNKNOWN_C_ERROR;
    }
  }

  /**
   * Runs a function that returns nothing.
   *
   * @param symbol The name of the function.
   * @param body The work of the function.
   */
  private void run(final String symbol, final Runnable body) {
    calls.computeIfAbsent(symbol, s -> new AtomicInteger()).incrementAndGet();
    try {
      body.run();
    } catch (final Violation e) {
      // recorded by the check that threw it
    } catch (final Throwable e) {
      violations.add(symbol + " threw " + e);
    }
  }

  private MemorySegment newHandle(final Object object) {
    final MemorySegment handle = arena.allocate(Long.BYTES);
    handles.put(handle.address(), object);
    return handle;
  }

  private <T> T handle(final MemorySegment pointer, final Class<T> type, final String symbol) {
    final Object object = handles.get(pointer.address());
    if (!type.isInstance(object)) {
      violations.add(symbol + " got an unknown or freed " + type.getSimpleName() + " handle");
      throw new Violation();
    }
    return type.cast(object);
  }

  private void freeHandle(final MemorySegment pointer, final Class<?> type, final String symbol) {
    if (MemorySegment.NULL.equals(pointer)) {
      return;
    }
    handle(pointer, type, symbol);
    handles.remove(pointer.address());
  }

  private static void writeAddress(final MemorySegment out, final MemorySegment value) {
    out.reinterpret(POINTER).set(ValueLayout.ADDRESS, 0, value);
  }

  private static String readString(final MemorySegment pointer) {
    return pointer.reinterpret(Long.MAX_VALUE).getString(0);
  }

  private MemorySegment newString(final String value) {
    final MemorySegment string = arena.allocateFrom(value);
    strings.put(string.address(), value);
    return string;
  }

  private MemorySegment newLongs(final long[] values) {
    final MemorySegment array = arena.allocate(Math.max(1, values.length) * (long) Long.BYTES);
    MemorySegment.copy(values, 0, array, ValueLayout.JAVA_LONG, 0, values.length);
    arrays.add(array.address());
    return array;
  }

  private void freeArray(final MemorySegment array, final String symbol) {
    if (MemorySegment.NULL.equals(array)) {
      return;
    }
    if (!arrays.remove(array.address())) {
      violations.add(symbol + " freed an unknown or freed array");
    }
  }

  private Tensor newTensor(final int type, final long[] shape) {
    long elements = 1;
    for (final long dimension : shape) {
      elements *= dimension;
    }
    final long byteSize = elements * elementSizes.get(type);
    return new Tensor(type, shape.clone(), arena.allocate(byteSize + DATA_GUARD, 64), byteSize);
  }

  int coreCreate(final MemorySegment core) {
    return status("ov_core_create", () -> {
      writeAddress(core, newHandle(new Core()));
      return OK;
    });
  }

  void coreFree(final MemorySegment core) {
    run("ov_core_free", () -> {
      freeHandle(core, Core.class, "ov_core_free");
      lastError = "";
    });
  }

  int compileModel(final MemorySegment core, final MemorySegment path, final MemorySegment device,
      final long propertyArguments, final MemorySegment model, final MemorySegment key,
      final MemorySegment value) {
    return status("ov_core_compile_model_from_file", () -> {
      handle(core, Core.class, "ov_core_compile_model_from_file");
      if (propertyArguments % 2 != 0 || propertyArguments > 2) {
        return INVALID_C_PARAM;
      }
      final Map<String, String> properties = new LinkedHashMap<>();
      if (propertyArguments == 2) {
        properties.put(readString(key), readString(value));
      }
      final Compiled result = new Compiled(readString(path), readString(device), properties);
      compiled.add(result);
      writeAddress(model, newHandle(result));
      return OK;
    });
  }

  void compiledModelFree(final MemorySegment model) {
    run("ov_compiled_model_free",
        () -> freeHandle(model, Compiled.class, "ov_compiled_model_free"));
  }

  int inputsSize(final MemorySegment model, final MemorySegment size) {
    return portsSize("ov_compiled_model_inputs_size", model, size, inputs);
  }

  int outputsSize(final MemorySegment model, final MemorySegment size) {
    return portsSize("ov_compiled_model_outputs_size", model, size, outputs);
  }

  private int portsSize(final String symbol, final MemorySegment model, final MemorySegment size,
      final List<PortSpec> ports) {
    return status(symbol, () -> {
      handle(model, Compiled.class, symbol);
      size.reinterpret(Long.BYTES).set(ValueLayout.JAVA_LONG, 0, ports.size());
      return OK;
    });
  }

  int inputByIndex(final MemorySegment model, final long index, final MemorySegment port) {
    return portByIndex("ov_compiled_model_input_by_index", model, index, port, inputs);
  }

  int outputByIndex(final MemorySegment model, final long index, final MemorySegment port) {
    return portByIndex("ov_compiled_model_output_by_index", model, index, port, outputs);
  }

  private int portByIndex(final String symbol, final MemorySegment model, final long index,
      final MemorySegment port, final List<PortSpec> ports) {
    return status(symbol, () -> {
      handle(model, Compiled.class, symbol);
      if (index < 0 || index >= ports.size()) {
        lastError = "Port index " + index + " is out of range";
        return GENERAL_ERROR;
      }
      writeAddress(port, newHandle(ports.get((int) index)));
      return OK;
    });
  }

  int createInferRequest(final MemorySegment model, final MemorySegment request) {
    return status("ov_compiled_model_create_infer_request", () -> {
      handle(model, Compiled.class, "ov_compiled_model_create_infer_request");
      writeAddress(request, newHandle(new Request(inputs.size())));
      return OK;
    });
  }

  int portName(final MemorySegment port, final MemorySegment name) {
    return status("ov_port_get_any_name", () -> {
      writeAddress(name, newString(handle(port, PortSpec.class, "ov_port_get_any_name").name()));
      return OK;
    });
  }

  int portElementType(final MemorySegment port, final MemorySegment type) {
    return status("ov_port_get_element_type", () -> {
      type.reinterpret(Integer.BYTES).set(ValueLayout.JAVA_INT, 0,
          handle(port, PortSpec.class, "ov_port_get_element_type").elementType());
      return OK;
    });
  }

  int portPartialShape(final MemorySegment port, final MemorySegment shape) {
    return status("ov_port_get_partial_shape", () -> {
      final PortSpec spec = handle(port, PortSpec.class, "ov_port_get_partial_shape");
      final MemorySegment out = shape.reinterpret(DIMENSION_BYTES + POINTER);
      if (spec.dims() == null) {
        out.set(ValueLayout.JAVA_LONG, 0, 0);
        out.set(ValueLayout.JAVA_LONG, Long.BYTES, -1);
        out.set(ValueLayout.ADDRESS, DIMENSION_BYTES, MemorySegment.NULL);
        return OK;
      }
      final long[] bounds = new long[2 * spec.dims().length];
      for (int d = 0; d < spec.dims().length; d++) {
        final long dimension = spec.dims()[d];
        bounds[2 * d] = dimension == DYNAMIC ? 0 : dimension;
        bounds[2 * d + 1] = dimension;
      }
      out.set(ValueLayout.JAVA_LONG, 0, spec.dims().length);
      out.set(ValueLayout.JAVA_LONG, Long.BYTES, spec.dims().length);
      out.set(ValueLayout.ADDRESS, DIMENSION_BYTES, newLongs(bounds));
      return OK;
    });
  }

  void portFree(final MemorySegment port) {
    run("ov_output_const_port_free",
        () -> freeHandle(port, PortSpec.class, "ov_output_const_port_free"));
  }

  void partialShapeFree(final MemorySegment shape) {
    run("ov_partial_shape_free", () -> freeArray(shape.reinterpret(DIMENSION_BYTES + POINTER)
        .get(ValueLayout.ADDRESS, DIMENSION_BYTES), "ov_partial_shape_free"));
  }

  int shapeCreate(final long rank, final MemorySegment dims, final MemorySegment shape) {
    return status("ov_shape_create", () -> {
      final long[] values = dims.reinterpret(rank * Long.BYTES).toArray(ValueLayout.JAVA_LONG);
      final MemorySegment out = shape.reinterpret(SHAPE.byteSize());
      out.set(ValueLayout.JAVA_LONG, 0, rank);
      out.set(ValueLayout.ADDRESS, Long.BYTES, newLongs(values));
      return OK;
    });
  }

  int shapeFree(final MemorySegment shape) {
    return status("ov_shape_free", () -> {
      final MemorySegment out = shape.reinterpret(SHAPE.byteSize());
      freeArray(out.get(ValueLayout.ADDRESS, Long.BYTES), "ov_shape_free");
      out.set(ValueLayout.ADDRESS, Long.BYTES, MemorySegment.NULL);
      return OK;
    });
  }

  int tensorCreate(final int type, final MemorySegment shape, final MemorySegment tensor) {
    return status("ov_tensor_create", () -> {
      if (!elementSizes.containsKey(type)) {
        return INVALID_C_PARAM;
      }
      final long rank = shape.get(ValueLayout.JAVA_LONG, 0);
      final long[] dims = shape.get(ValueLayout.ADDRESS, Long.BYTES)
          .reinterpret(rank * Long.BYTES).toArray(ValueLayout.JAVA_LONG);
      writeAddress(tensor, newHandle(newTensor(type, dims)));
      return OK;
    });
  }

  int tensorData(final MemorySegment tensor, final MemorySegment data) {
    return status("ov_tensor_data", () -> {
      writeAddress(data, handle(tensor, Tensor.class, "ov_tensor_data").data());
      return OK;
    });
  }

  int tensorShape(final MemorySegment tensor, final MemorySegment shape) {
    return status("ov_tensor_get_shape", () -> {
      final long[] dims = handle(tensor, Tensor.class, "ov_tensor_get_shape").shape();
      final MemorySegment out = shape.reinterpret(SHAPE.byteSize());
      out.set(ValueLayout.JAVA_LONG, 0, dims.length);
      out.set(ValueLayout.ADDRESS, Long.BYTES, newLongs(dims));
      return OK;
    });
  }

  int tensorElementType(final MemorySegment tensor, final MemorySegment type) {
    return status("ov_tensor_get_element_type", () -> {
      type.reinterpret(Integer.BYTES).set(ValueLayout.JAVA_INT, 0,
          handle(tensor, Tensor.class, "ov_tensor_get_element_type").type());
      return OK;
    });
  }

  int tensorByteSize(final MemorySegment tensor, final MemorySegment size) {
    return status("ov_tensor_get_byte_size", () -> {
      size.reinterpret(Long.BYTES).set(ValueLayout.JAVA_LONG, 0,
          handle(tensor, Tensor.class, "ov_tensor_get_byte_size").byteSize());
      return OK;
    });
  }

  void tensorFree(final MemorySegment tensor) {
    run("ov_tensor_free", () -> freeHandle(tensor, Tensor.class, "ov_tensor_free"));
  }

  int setInputTensor(final MemorySegment request, final long index, final MemorySegment tensor) {
    return status("ov_infer_request_set_input_tensor_by_index", () -> {
      final Request target =
          handle(request, Request.class, "ov_infer_request_set_input_tensor_by_index");
      final Tensor value =
          handle(tensor, Tensor.class, "ov_infer_request_set_input_tensor_by_index");
      if (index < 0 || index >= target.inputs.length) {
        lastError = "Input index " + index + " is out of range";
        return GENERAL_ERROR;
      }
      target.inputs[(int) index] = value;
      return OK;
    });
  }

  int infer(final MemorySegment request) {
    return status("ov_infer_request_infer", () -> {
      final Request target = handle(request, Request.class, "ov_infer_request_infer");
      if (!target.busy.compareAndSet(false, true)) {
        violations.add("ov_infer_request_infer entered by two threads at once");
        return REQUEST_BUSY;
      }
      try {
        return compute(target);
      } finally {
        target.busy.set(false);
      }
    });
  }

  /**
   * Computes the outputs of one inference from the inputs set on a request.
   *
   * @param request The request.
   * @return The status.
   */
  private int compute(final Request request) {
    final Map<String, long[][]> values = new HashMap<>();
    long batch = -1;
    long width = -1;
    for (int i = 0; i < inputs.size(); i++) {
      final Tensor tensor = request.inputs[i];
      final PortSpec port = inputs.get(i);
      if (tensor == null || tensor.type() != port.elementType() || tensor.shape().length != 2
          || batch >= 0 && (tensor.shape()[0] != batch || tensor.shape()[1] != width)) {
        lastError = "The input " + port.name() + " is missing or does not match";
        return GENERAL_ERROR;
      }
      batch = tensor.shape()[0];
      width = tensor.shape()[1];
      values.put(port.name(), read(tensor));
    }
    lastInputs = Map.copyOf(values);
    inferenceShapes.add(new long[] {batch, width});
    if (inferenceDelayMillis > 0) {
      try {
        Thread.sleep(inferenceDelayMillis);
      } catch (final InterruptedException e) {
        Thread.currentThread().interrupt();
      }
    }
    final long[][] ids = values.get(OpenVinoTextEmbedder.INPUT_IDS);
    final long[][] mask = values.get(OpenVinoTextEmbedder.ATTENTION_MASK);
    final Tensor[] results = new Tensor[outputs.size()];
    for (int o = 0; o < results.length; o++) {
      final PortSpec port = outputs.get(o);
      if (outputShape != null) {
        results[o] = newTensor(outputType, outputShape);
        results[o].data().fill((byte) 0);
        continue;
      }
      final long last = port.dims()[port.dims().length - 1];
      final long hidden = last == DYNAMIC ? dynamicHidden : last;
      final boolean tokens = port.dims().length == 3;
      results[o] = newTensor(port.elementType(),
          tokens ? new long[] {batch, width, hidden} : new long[] {batch, hidden});
      long index = 0;
      for (int b = 0; b < batch; b++) {
        if (tokens) {
          for (int t = 0; t < width; t++) {
            for (int h = 0; h < hidden; h++) {
              write(results[o], index++, h == 0 ? ids[b][t] : h == 1 ? t : h);
            }
          }
        } else {
          long count = 0;
          long sum = 0;
          for (int t = 0; t < width; t++) {
            if (mask == null || mask[b][t] == 1) {
              count++;
              sum += ids[b][t];
            }
          }
          for (int h = 0; h < hidden; h++) {
            write(results[o], index++, h == 0 ? count : h == 1 ? sum : h);
          }
        }
      }
    }
    request.outputs = results;
    return OK;
  }

  private long[][] read(final Tensor tensor) {
    final int rows = (int) tensor.shape()[0];
    final int columns = (int) tensor.shape()[1];
    final long[][] values = new long[rows][columns];
    final boolean wide = elementSizes.get(tensor.type()) == Long.BYTES;
    for (int r = 0; r < rows; r++) {
      for (int c = 0; c < columns; c++) {
        final long index = (long) r * columns + c;
        values[r][c] = wide ? tensor.data().getAtIndex(ValueLayout.JAVA_LONG, index)
            : tensor.data().getAtIndex(ValueLayout.JAVA_INT, index);
      }
    }
    return values;
  }

  private static void write(final Tensor tensor, final long index, final float value) {
    switch (tensor.type()) {
      case F32 -> tensor.data().setAtIndex(ValueLayout.JAVA_FLOAT, index, value);
      case F16 -> tensor.data().setAtIndex(ValueLayout.JAVA_SHORT, index,
          Float.floatToFloat16(value));
      case BF16 -> tensor.data().setAtIndex(ValueLayout.JAVA_SHORT, index,
          (short) (Float.floatToRawIntBits(value) >>> Short.SIZE));
      default -> throw new IllegalStateException("No floating-point type: " + tensor.type());
    }
  }

  int outputTensor(final MemorySegment request, final long index, final MemorySegment tensor) {
    return status("ov_infer_request_get_output_tensor_by_index", () -> {
      final Request target =
          handle(request, Request.class, "ov_infer_request_get_output_tensor_by_index");
      if (target.outputs == null || index < 0 || index >= target.outputs.length) {
        lastError = "Output " + index + " is not computed";
        return GENERAL_ERROR;
      }
      writeAddress(tensor, newHandle(target.outputs[(int) index]));
      return OK;
    });
  }

  void inferRequestFree(final MemorySegment request) {
    run("ov_infer_request_free",
        () -> freeHandle(request, Request.class, "ov_infer_request_free"));
  }

  MemorySegment lastErrorMessage() {
    calls.computeIfAbsent("ov_get_last_err_msg", s -> new AtomicInteger()).incrementAndGet();
    try {
      final String message = lastError;
      return message.isEmpty() ? MemorySegment.NULL : newString(message);
    } catch (final Throwable e) {
      violations.add("ov_get_last_err_msg threw " + e);
      return MemorySegment.NULL;
    }
  }

  void free(final MemorySegment content) {
    run("ov_free", () -> {
      if (!MemorySegment.NULL.equals(content) && strings.remove(content.address()) == null) {
        violations.add("ov_free got an unknown or freed string");
      }
    });
  }
}
