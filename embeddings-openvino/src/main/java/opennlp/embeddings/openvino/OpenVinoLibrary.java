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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import opennlp.tools.util.StringUtil;

/**
 * Downcall bindings to the subset of the OpenVINO C API that embedding needs, written by hand
 * from the headers in {@code runtime/include/openvino/c}. The layouts assume a 64-bit platform,
 * where {@code size_t} and {@code int64_t} are 64 bits wide and enumerations 32 bits. The element
 * type codes are those of OpenVINO 2025.1 and later; binding a library checks them.
 *
 * <p>Every call that returns an {@code ov_status_e} is checked: a nonzero status becomes an
 * {@link IllegalStateException} that names the function and the status. For the statuses that
 * OpenVINO returns for a C++ exception, {@code GENERAL_ERROR}, {@code NOT_IMPLEMENTED},
 * {@code REQUEST_BUSY}, {@code INFER_CANCELLED} and {@code UNKNOW_EXCEPTION}, the message of
 * {@code ov_get_last_err_msg} is added. OpenVINO keeps that message once per process and sets it
 * only for those statuses, so it is not read for the others, where it would be left over from an
 * earlier failure; a failure on another thread at the same time can still replace it. The handles
 * returned by the library are owned by the caller, which frees them with the matching
 * {@code free} method of this class.</p>
 *
 * <p>A library file is loaded once per process and stays loaded until the process ends,
 * because unloading OpenVINO while its worker threads run is not safe. Instances are immutable
 * and thread-safe; the thread safety of the native objects is that of OpenVINO: a core and a
 * compiled model can be shared, an infer request must be used by one thread at a time.</p>
 */
final class OpenVinoLibrary {

  /** The {@code ov_element_type_e} value of {@code I32} in OpenVINO 2025.1 and later. */
  static final int ELEMENT_I32 = 9;

  /** The {@code ov_element_type_e} value of {@code I64} in OpenVINO 2025.1 and later. */
  static final int ELEMENT_I64 = 10;

  /** The layout of {@code ov_shape_t}: the rank and a pointer to the dimensions. */
  static final StructLayout SHAPE = MemoryLayout.structLayout(
      ValueLayout.JAVA_LONG.withName("rank"), ValueLayout.ADDRESS.withName("dims"));

  /** The layout of {@code ov_dimension_t}: the inclusive lower and upper bound. */
  static final StructLayout DIMENSION = MemoryLayout.structLayout(
      ValueLayout.JAVA_LONG.withName("min"), ValueLayout.JAVA_LONG.withName("max"));

  /** The layout of {@code ov_partial_shape_t}: the rank as a dimension and the dimensions. */
  static final StructLayout PARTIAL_SHAPE = MemoryLayout.structLayout(
      DIMENSION.withName("rank"), ValueLayout.ADDRESS.withName("dims"));

  /** The key of the OpenVINO property that sets the floating-point precision of inference. */
  static final String INFERENCE_PRECISION_HINT = "INFERENCE_PRECISION_HINT";

  /** The base name of the OpenVINO core library that the C library links against. */
  static final String CORE_LIBRARY = "openvino";

  /** The base name of the threading library that the OpenVINO core library links against. */
  static final String TBB_LIBRARY = "tbb";

  private static final int OK = 0;
  private static final String[] STATUS_NAMES = {"OK", "GENERAL_ERROR", "NOT_IMPLEMENTED",
      "NETWORK_NOT_LOADED", "PARAMETER_MISMATCH", "NOT_FOUND", "OUT_OF_BOUNDS", "UNEXPECTED",
      "REQUEST_BUSY", "RESULT_NOT_READY", "NOT_ALLOCATED", "INFER_NOT_STARTED",
      "NETWORK_NOT_READ", "INFER_CANCELLED", "INVALID_C_PARAM", "UNKNOWN_C_ERROR",
      "NOT_IMPLEMENT_C_METHOD", "UNKNOW_EXCEPTION"};
  /**
   * The statuses that OpenVINO returns for a C++ exception, after storing its message for
   * {@code ov_get_last_err_msg}.
   */
  private static final Set<Integer> EXCEPTION_STATUSES = statuses("GENERAL_ERROR",
      "NOT_IMPLEMENTED", "REQUEST_BUSY", "INFER_CANCELLED", "UNKNOW_EXCEPTION");
  private static final int COMPILE_FIXED_ARGUMENTS = 5;
  private static final int NOT_VARIADIC = -1;
  private static final long NUL_TERMINATED = Long.MAX_VALUE;

  private static final String CORE_CREATE = "ov_core_create";
  private static final String CORE_FREE = "ov_core_free";
  private static final String COMPILE_MODEL = "ov_core_compile_model_from_file";
  /** The key of the variadic call of {@value #COMPILE_MODEL} with one property. */
  private static final String COMPILE_MODEL_WITH_PROPERTY = COMPILE_MODEL + " with a property";
  private static final String COMPILED_MODEL_FREE = "ov_compiled_model_free";
  private static final String INPUTS_SIZE = "ov_compiled_model_inputs_size";
  private static final String INPUT_BY_INDEX = "ov_compiled_model_input_by_index";
  private static final String OUTPUTS_SIZE = "ov_compiled_model_outputs_size";
  private static final String OUTPUT_BY_INDEX = "ov_compiled_model_output_by_index";
  private static final String CREATE_INFER_REQUEST = "ov_compiled_model_create_infer_request";
  private static final String PORT_ANY_NAME = "ov_port_get_any_name";
  private static final String PORT_ELEMENT_TYPE = "ov_port_get_element_type";
  private static final String PORT_PARTIAL_SHAPE = "ov_port_get_partial_shape";
  private static final String PORT_FREE = "ov_output_const_port_free";
  private static final String PARTIAL_SHAPE_FREE = "ov_partial_shape_free";
  private static final String SHAPE_CREATE = "ov_shape_create";
  private static final String SHAPE_FREE = "ov_shape_free";
  private static final String TENSOR_CREATE = "ov_tensor_create";
  private static final String TENSOR_DATA = "ov_tensor_data";
  private static final String TENSOR_SHAPE = "ov_tensor_get_shape";
  private static final String TENSOR_ELEMENT_TYPE = "ov_tensor_get_element_type";
  private static final String TENSOR_BYTE_SIZE = "ov_tensor_get_byte_size";
  private static final String TENSOR_FREE = "ov_tensor_free";
  private static final String SET_INPUT_TENSOR = "ov_infer_request_set_input_tensor_by_index";
  private static final String INFER = "ov_infer_request_infer";
  private static final String GET_OUTPUT_TENSOR = "ov_infer_request_get_output_tensor_by_index";
  private static final String INFER_REQUEST_FREE = "ov_infer_request_free";
  private static final String LAST_ERROR = "ov_get_last_err_msg";
  private static final String FREE = "ov_free";

  private static final FunctionDescriptor STATUS_OF_ADDRESS =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);
  private static final FunctionDescriptor STATUS_OF_TWO_ADDRESSES =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
  private static final FunctionDescriptor STATUS_OF_ADDRESS_INDEX_ADDRESS =
      FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS);
  private static final FunctionDescriptor VOID_OF_ADDRESS =
      FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

  /** The functions this class calls, by key, with their symbols and C signatures. */
  private static final Map<String, Function> FUNCTIONS = Map.ofEntries(
      function(CORE_CREATE, STATUS_OF_ADDRESS),
      function(CORE_FREE, VOID_OF_ADDRESS),
      Map.entry(COMPILE_MODEL, new Function(COMPILE_MODEL, FunctionDescriptor.of(
          ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG, ValueLayout.ADDRESS), COMPILE_FIXED_ARGUMENTS)),
      Map.entry(COMPILE_MODEL_WITH_PROPERTY, new Function(COMPILE_MODEL, FunctionDescriptor.of(
          ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
          ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
          COMPILE_FIXED_ARGUMENTS)),
      function(COMPILED_MODEL_FREE, VOID_OF_ADDRESS),
      function(INPUTS_SIZE, STATUS_OF_TWO_ADDRESSES),
      function(INPUT_BY_INDEX, STATUS_OF_ADDRESS_INDEX_ADDRESS),
      function(OUTPUTS_SIZE, STATUS_OF_TWO_ADDRESSES),
      function(OUTPUT_BY_INDEX, STATUS_OF_ADDRESS_INDEX_ADDRESS),
      function(CREATE_INFER_REQUEST, STATUS_OF_TWO_ADDRESSES),
      function(PORT_ANY_NAME, STATUS_OF_TWO_ADDRESSES),
      function(PORT_ELEMENT_TYPE, STATUS_OF_TWO_ADDRESSES),
      function(PORT_PARTIAL_SHAPE, STATUS_OF_TWO_ADDRESSES),
      function(PORT_FREE, VOID_OF_ADDRESS),
      function(PARTIAL_SHAPE_FREE, VOID_OF_ADDRESS),
      function(SHAPE_CREATE, FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG,
          ValueLayout.ADDRESS, ValueLayout.ADDRESS)),
      function(SHAPE_FREE, STATUS_OF_ADDRESS),
      function(TENSOR_CREATE, FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
          SHAPE, ValueLayout.ADDRESS)),
      function(TENSOR_DATA, STATUS_OF_TWO_ADDRESSES),
      function(TENSOR_SHAPE, STATUS_OF_TWO_ADDRESSES),
      function(TENSOR_ELEMENT_TYPE, STATUS_OF_TWO_ADDRESSES),
      function(TENSOR_BYTE_SIZE, STATUS_OF_TWO_ADDRESSES),
      function(TENSOR_FREE, VOID_OF_ADDRESS),
      function(SET_INPUT_TENSOR, STATUS_OF_ADDRESS_INDEX_ADDRESS),
      function(INFER, STATUS_OF_ADDRESS),
      function(GET_OUTPUT_TENSOR, STATUS_OF_ADDRESS_INDEX_ADDRESS),
      function(INFER_REQUEST_FREE, VOID_OF_ADDRESS),
      function(LAST_ERROR, FunctionDescriptor.of(ValueLayout.ADDRESS)),
      function(FREE, VOID_OF_ADDRESS));

  /**
   * The element types this module creates or reads, checked against the library by
   * {@link #bind(Path, SymbolLookup)}.
   */
  private static final List<ElementType> ELEMENT_TYPES = List.of(
      new ElementType("I64", ELEMENT_I64, Long.BYTES),
      new ElementType("I32", ELEMENT_I32, Integer.BYTES),
      new ElementType(FloatFormat.F32.name(), FloatFormat.F32.code(), FloatFormat.F32.byteSize()),
      new ElementType(FloatFormat.F16.name(), FloatFormat.F16.code(), FloatFormat.F16.byteSize()),
      new ElementType(FloatFormat.BF16.name(), FloatFormat.BF16.code(),
          FloatFormat.BF16.byteSize()));

  /** The library loaded so far, by file, at most one. Guarded by itself. */
  private static final Map<Path, OpenVinoLibrary> LOADED = new HashMap<>();

  private final Path file;
  private final Map<String, MethodHandle> handles;

  /**
   * A port of a compiled model.
   *
   * @param index The index of the port among the inputs or the outputs.
   * @param name A tensor name of the port.
   * @param elementType The {@code ov_element_type_e} value of the port.
   * @param rank The rank of the port, or {@code -1} if it is dynamic.
   * @param lastDimension The last dimension, or {@code -1} if it is dynamic or the rank is
   *     {@code 0} or dynamic.
   */
  record Port(int index, String name, int elementType, int rank, long lastDimension) {
  }

  /**
   * A C function.
   *
   * @param symbol The name of the function in the library.
   * @param descriptor The C signature of the call.
   * @param firstVariadic The index of the first variadic argument, or {@code -1} if the function
   *     is not variadic.
   */
  private record Function(String symbol, FunctionDescriptor descriptor, int firstVariadic) {
  }

  /**
   * An element type of OpenVINO.
   *
   * @param name The name of the type in OpenVINO.
   * @param code The {@code ov_element_type_e} value of the type.
   * @param byteSize The size of one element in bytes.
   */
  private record ElementType(String name, int code, int byteSize) {
  }

  /**
   * Looks statuses up by name.
   *
   * @param names Names of {@link #STATUS_NAMES}.
   * @return The {@code ov_status_e} values, the negated indices of the names.
   */
  private static Set<Integer> statuses(final String... names) {
    final List<String> all = List.of(STATUS_NAMES);
    final Set<Integer> statuses = new HashSet<>();
    for (final String name : names) {
      statuses.add(-all.indexOf(name));
    }
    return Set.copyOf(statuses);
  }

  /**
   * Describes a function that is not variadic, keyed by its symbol.
   *
   * @param symbol The name of the function in the library.
   * @param descriptor The C signature of the function.
   * @return The map entry.
   */
  private static Map.Entry<String, Function> function(final String symbol,
      final FunctionDescriptor descriptor) {
    return Map.entry(symbol, new Function(symbol, descriptor, NOT_VARIADIC));
  }

  /**
   * @param file The library file.
   * @param handles The downcall handle of every function in {@link #FUNCTIONS}.
   */
  private OpenVinoLibrary(final Path file, final Map<String, MethodHandle> handles) {
    this.file = file;
    this.handles = handles;
  }

  /**
   * Loads the OpenVINO C library, once per process and file. Before the library itself, the
   * OpenVINO core library in its directory and the threading library in
   * {@code ../../3rdparty/tbb/lib} relative to it are loaded if they exist, the layout of an
   * OpenVINO archive, so that the system loader finds them without {@code LD_LIBRARY_PATH}.
   *
   * <p>One process loads one OpenVINO installation: two would load two copies of the OpenVINO
   * core library with the same soname, which the system loader does not keep apart.</p>
   *
   * @param file The C library file, such as {@code libopenvino_c.so}.
   * @return The bindings.
   * @throws IOException Thrown if a library cannot be loaded, if a function is missing, if the
   *     library numbers element types as OpenVINO 2025.0 and earlier do, if native access is not
   *     enabled for this module, or if another C library file is already loaded.
   */
  static OpenVinoLibrary load(final Path file) throws IOException {
    final Path absolute = file.toAbsolutePath().normalize();
    synchronized (LOADED) {
      final OpenVinoLibrary loaded = LOADED.get(absolute);
      if (loaded != null) {
        return loaded;
      }
      if (!LOADED.isEmpty()) {
        throw new IOException("Cannot load the OpenVINO C library " + absolute
            + ", since this process has loaded " + LOADED.keySet().iterator().next());
      }
      final Path directory = absolute.getParent();
      final Path tbb = directory.resolve("../../3rdparty/tbb/lib")
          .resolve(System.mapLibraryName(TBB_LIBRARY)).normalize();
      for (final Path companion : List.of(tbb,
          directory.resolve(System.mapLibraryName(CORE_LIBRARY)))) {
        if (Files.isRegularFile(companion)) {
          lookup(companion);
        }
      }
      final OpenVinoLibrary library = bind(absolute, lookup(absolute));
      LOADED.put(absolute, library);
      return library;
    }
  }

  /**
   * Binds the functions this class calls to the symbols of a library that is already loaded,
   * and checks that the library numbers element types as this class does: OpenVINO 2025.0 and
   * earlier number them one higher, which would make a tensor of another element size than the
   * one this module writes or reads. {@link #load(Path)} calls it for the OpenVINO C library;
   * the tests call it for a stand-in.
   *
   * @param file The library file, reported by {@link #file()} and in messages.
   * @param symbols The symbols of the library.
   * @return The bindings.
   * @throws IOException Thrown if a function is missing, or if an element type that this module
   *     uses is unknown to the library or has another size there.
   */
  static OpenVinoLibrary bind(final Path file, final SymbolLookup symbols) throws IOException {
    final Linker linker = Linker.nativeLinker();
    final Map<String, MethodHandle> handles = new HashMap<>();
    for (final Map.Entry<String, Function> entry : FUNCTIONS.entrySet()) {
      final Function function = entry.getValue();
      final MemorySegment address = symbols.find(function.symbol()).orElseThrow(
          () -> new IOException("The OpenVINO C library " + file + " has no function "
              + function.symbol()));
      handles.put(entry.getKey(), function.firstVariadic() == NOT_VARIADIC
          ? linker.downcallHandle(address, function.descriptor())
          : linker.downcallHandle(address, function.descriptor(),
              Linker.Option.firstVariadicArg(function.firstVariadic())));
    }
    final OpenVinoLibrary library = new OpenVinoLibrary(file, Map.copyOf(handles));
    library.checkElementTypes();
    return library;
  }

  /**
   * Creates a tensor of one element of every type in {@link #ELEMENT_TYPES} and compares its size
   * with the expected one.
   *
   * @throws IOException Thrown if a type is unknown to the library or has another size there.
   */
  private void checkElementTypes() throws IOException {
    for (final ElementType type : ELEMENT_TYPES) {
      final String prefix = "The OpenVINO C library " + file + " does not number its element "
          + "types as OpenVINO 2025.1 and later do, which this add-on needs: " + type.name()
          + " (code " + type.code() + ")";
      final long byteSize;
      try {
        final MemorySegment tensor = createTensor(type.code(), 1);
        try {
          byteSize = tensorByteSize(tensor);
        } finally {
          freeTensor(tensor);
        }
      } catch (final IllegalStateException e) {
        throw new IOException(prefix + " is unknown: " + e.getMessage(), e);
      }
      if (byteSize != type.byteSize()) {
        throw new IOException(prefix + " has " + byteSize + " bytes instead of "
            + type.byteSize());
      }
    }
  }

  /**
   * Opens a library for the lifetime of the process.
   *
   * @param file The library file.
   * @return The symbols of the library.
   * @throws IOException Thrown if the library cannot be loaded or if native access is not
   *     enabled for this module.
   */
  private static SymbolLookup lookup(final Path file) throws IOException {
    try {
      return SymbolLookup.libraryLookup(file, Arena.global());
    } catch (final IllegalCallerException e) {
      throw new IOException("Native access is not enabled for the OpenVINO add-on; start the JVM "
          + "with --enable-native-access=ALL-UNNAMED, or the module name on the module path", e);
    } catch (final IllegalArgumentException e) {
      throw new IOException("Cannot load the native library " + file + ": " + e.getMessage(), e);
    }
  }

  /**
   * {@return the absolute file of the C library}
   */
  Path file() {
    return file;
  }

  /**
   * Creates an OpenVINO core, {@code ov_core_create}.
   *
   * @return The core. Free it with {@link #freeCore(MemorySegment)}.
   * @throws IllegalStateException Thrown if the call fails.
   */
  MemorySegment createCore() {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment core = arena.allocate(ValueLayout.ADDRESS);
      check(CORE_CREATE, core);
      return core.get(ValueLayout.ADDRESS, 0);
    }
  }

  /**
   * Reads and compiles a model file, {@code ov_core_compile_model_from_file}.
   *
   * @param core The core.
   * @param model The ONNX or IR model file.
   * @param device The OpenVINO device name, such as {@code CPU}.
   * @param inferencePrecision The value of the {@value #INFERENCE_PRECISION_HINT} property, such
   *     as {@code f32}, or {@code null} for the default of the device.
   * @return The compiled model. Free it with {@link #freeCompiledModel(MemorySegment)}.
   * @throws IllegalStateException Thrown if the call fails.
   */
  MemorySegment compileModel(final MemorySegment core, final Path model, final String device,
      final String inferencePrecision) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment compiled = arena.allocate(ValueLayout.ADDRESS);
      final MemorySegment path = arena.allocateFrom(model.toString());
      final MemorySegment name = arena.allocateFrom(device);
      if (inferencePrecision == null) {
        check(COMPILE_MODEL, core, path, name, 0L, compiled);
      } else {
        // The count is that of the variadic arguments: one key and one value.
        check(COMPILE_MODEL_WITH_PROPERTY, core, path, name, 2L, compiled,
            arena.allocateFrom(INFERENCE_PRECISION_HINT), arena.allocateFrom(inferencePrecision));
      }
      return compiled.get(ValueLayout.ADDRESS, 0);
    }
  }

  /**
   * Describes the inputs of a compiled model.
   *
   * @param compiledModel The compiled model.
   * @return The inputs, in index order.
   * @throws IllegalStateException Thrown if a call fails.
   */
  List<Port> inputs(final MemorySegment compiledModel) {
    return ports(compiledModel, INPUTS_SIZE, INPUT_BY_INDEX);
  }

  /**
   * Describes the outputs of a compiled model.
   *
   * @param compiledModel The compiled model.
   * @return The outputs, in index order.
   * @throws IllegalStateException Thrown if a call fails.
   */
  List<Port> outputs(final MemorySegment compiledModel) {
    return ports(compiledModel, OUTPUTS_SIZE, OUTPUT_BY_INDEX);
  }

  /**
   * Creates an infer request, {@code ov_compiled_model_create_infer_request}.
   *
   * @param compiledModel The compiled model.
   * @return The infer request. Free it with {@link #freeInferRequest(MemorySegment)}.
   * @throws IllegalStateException Thrown if the call fails.
   */
  MemorySegment createInferRequest(final MemorySegment compiledModel) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment request = arena.allocate(ValueLayout.ADDRESS);
      check(CREATE_INFER_REQUEST, compiledModel, request);
      return request.get(ValueLayout.ADDRESS, 0);
    }
  }

  /**
   * Creates a tensor that OpenVINO allocates, {@code ov_tensor_create}.
   *
   * @param elementType The {@code ov_element_type_e} value of the elements.
   * @param dimensions The shape of the tensor.
   * @return The tensor. Free it with {@link #freeTensor(MemorySegment)}.
   * @throws IllegalStateException Thrown if a call fails.
   */
  MemorySegment createTensor(final int elementType, final long... dimensions) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment shape = arena.allocate(SHAPE);
      check(SHAPE_CREATE, (long) dimensions.length,
          arena.allocateFrom(ValueLayout.JAVA_LONG, dimensions), shape);
      final MemorySegment tensor = arena.allocate(ValueLayout.ADDRESS);
      try {
        check(TENSOR_CREATE, elementType, shape, tensor);
      } catch (final RuntimeException e) {
        freeShape(shape, e);
        throw e;
      }
      freeShape(shape, null);
      return tensor.get(ValueLayout.ADDRESS, 0);
    }
  }

  /**
   * Gives access to the data of a tensor, {@code ov_tensor_data}, after checking with
   * {@code ov_tensor_get_byte_size} that the tensor holds at least {@code byteSize} bytes, so
   * that the returned segment never reaches past the tensor.
   *
   * @param tensor The tensor.
   * @param byteSize The size of the data in bytes.
   * @return The data, valid until the tensor is freed or its owner changes it.
   * @throws IllegalStateException Thrown if a call fails or the tensor holds fewer bytes.
   */
  MemorySegment tensorData(final MemorySegment tensor, final long byteSize) {
    final long held = tensorByteSize(tensor);
    if (held < byteSize) {
      throw new IllegalStateException("The tensor holds " + held + " bytes, but " + byteSize
          + " are needed");
    }
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment data = arena.allocate(ValueLayout.ADDRESS);
      check(TENSOR_DATA, tensor, data);
      return data.get(ValueLayout.ADDRESS, 0).reinterpret(byteSize);
    }
  }

  /**
   * Reads the size of the data of a tensor, {@code ov_tensor_get_byte_size}.
   *
   * @param tensor The tensor.
   * @return The size in bytes.
   * @throws IllegalStateException Thrown if the call fails.
   */
  long tensorByteSize(final MemorySegment tensor) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment size = arena.allocate(ValueLayout.JAVA_LONG);
      check(TENSOR_BYTE_SIZE, tensor, size);
      return size.get(ValueLayout.JAVA_LONG, 0);
    }
  }

  /**
   * Reads the shape of a tensor, {@code ov_tensor_get_shape}.
   *
   * @param tensor The tensor.
   * @return The dimensions.
   * @throws IllegalStateException Thrown if a call fails.
   */
  long[] tensorShape(final MemorySegment tensor) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment shape = arena.allocate(SHAPE);
      check(TENSOR_SHAPE, tensor, shape);
      final long[] dimensions;
      try {
        final long rank = shape.get(ValueLayout.JAVA_LONG, 0);
        dimensions = shape.get(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG.byteSize())
            .reinterpret(rank * Long.BYTES).toArray(ValueLayout.JAVA_LONG);
      } catch (final RuntimeException e) {
        freeShape(shape, e);
        throw e;
      }
      freeShape(shape, null);
      return dimensions;
    }
  }

  /**
   * Frees the dimensions of a shape, {@code ov_shape_free}.
   *
   * @param shape The shape.
   * @param primary The failure being thrown, which a failure of this call is added to as
   *     suppressed, or {@code null} to throw a failure of this call.
   * @throws IllegalStateException Thrown if the call fails and {@code primary} is {@code null}.
   */
  private void freeShape(final MemorySegment shape, final RuntimeException primary) {
    if (primary == null) {
      check(SHAPE_FREE, shape);
      return;
    }
    try {
      check(SHAPE_FREE, shape);
    } catch (final RuntimeException e) {
      primary.addSuppressed(e);
    }
  }

  /**
   * Reads the element type of a tensor, {@code ov_tensor_get_element_type}.
   *
   * @param tensor The tensor.
   * @return The {@code ov_element_type_e} value.
   * @throws IllegalStateException Thrown if the call fails.
   */
  int tensorElementType(final MemorySegment tensor) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment type = arena.allocate(ValueLayout.JAVA_INT);
      check(TENSOR_ELEMENT_TYPE, tensor, type);
      return type.get(ValueLayout.JAVA_INT, 0);
    }
  }

  /**
   * Sets an input tensor of an infer request,
   * {@code ov_infer_request_set_input_tensor_by_index}. The request keeps its own reference to
   * the tensor.
   *
   * @param request The infer request.
   * @param index The index of the input.
   * @param tensor The tensor.
   * @throws IllegalStateException Thrown if the call fails.
   */
  void setInputTensor(final MemorySegment request, final int index, final MemorySegment tensor) {
    check(SET_INPUT_TENSOR, request, (long) index, tensor);
  }

  /**
   * Runs an inference, {@code ov_infer_request_infer}.
   *
   * @param request The infer request.
   * @throws IllegalStateException Thrown if the call fails.
   */
  void infer(final MemorySegment request) {
    check(INFER, request);
  }

  /**
   * Gets an output tensor of an infer request,
   * {@code ov_infer_request_get_output_tensor_by_index}.
   *
   * @param request The infer request.
   * @param index The index of the output.
   * @return The tensor. Free it with {@link #freeTensor(MemorySegment)}.
   * @throws IllegalStateException Thrown if the call fails.
   */
  MemorySegment outputTensor(final MemorySegment request, final int index) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment tensor = arena.allocate(ValueLayout.ADDRESS);
      check(GET_OUTPUT_TENSOR, request, (long) index, tensor);
      return tensor.get(ValueLayout.ADDRESS, 0);
    }
  }

  /**
   * Frees a core, {@code ov_core_free}.
   *
   * @param core The core.
   */
  void freeCore(final MemorySegment core) {
    invoke(CORE_FREE, core);
  }

  /**
   * Frees a compiled model, {@code ov_compiled_model_free}.
   *
   * @param compiledModel The compiled model.
   */
  void freeCompiledModel(final MemorySegment compiledModel) {
    invoke(COMPILED_MODEL_FREE, compiledModel);
  }

  /**
   * Frees an infer request, {@code ov_infer_request_free}.
   *
   * @param request The infer request.
   */
  void freeInferRequest(final MemorySegment request) {
    invoke(INFER_REQUEST_FREE, request);
  }

  /**
   * Frees a tensor handle, {@code ov_tensor_free}. An infer request that holds the tensor keeps
   * its own reference.
   *
   * @param tensor The tensor.
   */
  void freeTensor(final MemorySegment tensor) {
    invoke(TENSOR_FREE, tensor);
  }

  /**
   * Describes the input or output ports of a compiled model.
   *
   * @param compiledModel The compiled model.
   * @param sizeFunction The function that counts the ports.
   * @param portFunction The function that gets a port by index.
   * @return The ports, in index order.
   * @throws IllegalStateException Thrown if a call fails.
   */
  private List<Port> ports(final MemorySegment compiledModel, final String sizeFunction,
      final String portFunction) {
    try (Arena arena = Arena.ofConfined()) {
      final MemorySegment size = arena.allocate(ValueLayout.JAVA_LONG);
      check(sizeFunction, compiledModel, size);
      final int count = Math.toIntExact(size.get(ValueLayout.JAVA_LONG, 0));
      final Port[] ports = new Port[count];
      final MemorySegment port = arena.allocate(ValueLayout.ADDRESS);
      for (int i = 0; i < count; i++) {
        check(portFunction, compiledModel, (long) i, port);
        final MemorySegment handle = port.get(ValueLayout.ADDRESS, 0);
        try {
          ports[i] = describe(arena, i, handle);
        } finally {
          invoke(PORT_FREE, handle);
        }
      }
      return List.of(ports);
    }
  }

  /**
   * Reads the name, element type and partial shape of a port.
   *
   * @param arena The arena for the output arguments.
   * @param index The index of the port.
   * @param port The port.
   * @return The description.
   * @throws IllegalStateException Thrown if a call fails.
   */
  private Port describe(final Arena arena, final int index, final MemorySegment port) {
    final MemorySegment namePointer = arena.allocate(ValueLayout.ADDRESS);
    check(PORT_ANY_NAME, port, namePointer);
    final String name = takeString(namePointer.get(ValueLayout.ADDRESS, 0));
    final MemorySegment type = arena.allocate(ValueLayout.JAVA_INT);
    check(PORT_ELEMENT_TYPE, port, type);
    final MemorySegment shape = arena.allocate(PARTIAL_SHAPE);
    check(PORT_PARTIAL_SHAPE, port, shape);
    try {
      final long rankMin = shape.get(ValueLayout.JAVA_LONG, 0);
      final long rankMax = shape.get(ValueLayout.JAVA_LONG, Long.BYTES);
      if (rankMin != rankMax || rankMin < 0) {
        return new Port(index, name, type.get(ValueLayout.JAVA_INT, 0), -1, -1);
      }
      final int rank = Math.toIntExact(rankMin);
      long last = -1;
      if (rank > 0) {
        final MemorySegment dimensions = shape.get(ValueLayout.ADDRESS, DIMENSION.byteSize())
            .reinterpret(rank * DIMENSION.byteSize());
        final long offset = (rank - 1) * DIMENSION.byteSize();
        final long min = dimensions.get(ValueLayout.JAVA_LONG, offset);
        final long max = dimensions.get(ValueLayout.JAVA_LONG, offset + Long.BYTES);
        last = min == max && min > 0 ? min : -1;
      }
      return new Port(index, name, type.get(ValueLayout.JAVA_INT, 0), rank, last);
    } finally {
      invoke(PARTIAL_SHAPE_FREE, shape);
    }
  }

  /**
   * Copies a string that OpenVINO allocated and frees it with {@code ov_free}.
   *
   * @param pointer The string, or {@code NULL}.
   * @return The string, empty for {@code NULL}.
   */
  private String takeString(final MemorySegment pointer) {
    if (MemorySegment.NULL.equals(pointer)) {
      return "";
    }
    try {
      return pointer.reinterpret(NUL_TERMINATED).getString(0);
    } finally {
      invoke(FREE, pointer);
    }
  }

  /**
   * Calls a function that returns an {@code ov_status_e} and checks the status.
   *
   * @param function The key of the function in {@link #FUNCTIONS}.
   * @param arguments The arguments, of the exact types of its descriptor.
   * @throws IllegalStateException Thrown if the status is not {@code OK}, with the message of
   *     {@code ov_get_last_err_msg} if the status is one of {@link #EXCEPTION_STATUSES}.
   */
  private void check(final String function, final Object... arguments) {
    final int status = (int) invoke(function, arguments);
    if (status != OK) {
      throw new IllegalStateException(failure(FUNCTIONS.get(function).symbol(), status,
          EXCEPTION_STATUSES.contains(status) ? lastError() : ""));
    }
  }

  /**
   * Formats the message of a failed call.
   *
   * @param function The name of the function.
   * @param status The status it returned.
   * @param detail The message of {@code ov_get_last_err_msg}, possibly empty.
   * @return The message.
   */
  static String failure(final String function, final int status, final String detail) {
    final String name = status <= 0 && -status < STATUS_NAMES.length
        ? STATUS_NAMES[-status] : "unknown status";
    final String message = function + " failed with status " + status + " (" + name + ")";
    return detail.isEmpty() ? message : message + ": " + detail;
  }

  /**
   * {@return the last error message of OpenVINO, {@code ov_get_last_err_msg}, without surrounding
   * white space, empty if there is none} The message is that of the process, not of the calling
   * thread.
   */
  private String lastError() {
    return StringUtil.trimUnicodeWhitespace(takeString((MemorySegment) invoke(LAST_ERROR)));
  }

  /**
   * Calls a function.
   *
   * @param function The key of the function in {@link #FUNCTIONS}.
   * @param arguments The arguments, of the exact types of its descriptor.
   * @return The result, or {@code null} for a {@code void} function.
   */
  private Object invoke(final String function, final Object... arguments) {
    try {
      return handles.get(function).invokeWithArguments(arguments);
    } catch (final RuntimeException | Error e) {
      throw e;
    } catch (final Throwable e) {
      throw new IllegalStateException("Cannot call " + function, e);
    }
  }
}
