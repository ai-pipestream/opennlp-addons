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
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import opennlp.tools.embeddings.TextEmbedder;
import opennlp.tools.embeddings.TextEmbedderProvider;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.ext.ProviderSpec;
import opennlp.tools.util.java.Experimental;

/**
 * Provides a {@link TextEmbedder} that runs a sentence-transformers model with
 * <a href="https://docs.openvino.ai/">OpenVINO</a> in the JVM process, under the name
 * {@value #NAME}. OpenVINO is called through its C API with the Java Foreign Function and Memory
 * API, so the module needs Java 22 or later, an installed OpenVINO runtime of version 2025.1 or
 * later and native access, granted with {@code --enable-native-access=ALL-UNNAMED}.
 *
 * <p>The provider supports a spec whose location is a local file named {@code *.onnx} or an
 * OpenVINO IR file named {@code *.xml}, in any letter case, and whose only options are those of
 * the {@code onnx} provider of OpenNLP core, {@value #VOCABULARY_OPTION},
 * {@value #LOWER_CASE_OPTION}, {@value #POOLING_OPTION}, {@value #NORMALIZE_OPTION},
 * {@value #MAX_LENGTH_OPTION} and {@value #PADDING_OPTION}, plus {@value #DEVICE_OPTION},
 * {@value #INFERENCE_PRECISION_OPTION} and {@value #LIBRARY_DIR_OPTION}. The shared options
 * mean the same as for the {@code onnx} provider, so the two providers are drop-in alternatives
 * for one spec, with two differences: the vocabulary must be a plain text file, and the padding
 * {@code auto} pads a batch to its longest input whenever the model masks padding out. The option
 * values are checked by {@link #create(ProviderSpec)}.</p>
 *
 * <p>An embedder created by this provider truncates text longer than {@value #MAX_LENGTH_OPTION}
 * tokens, keeping the final separator token, and runs empty text as the classification and
 * separator tokens. It is safe for concurrent use until it is closed: the compiled model is
 * shared, and every concurrent call takes an OpenVINO infer request of its own from a pool, which
 * grows to the highest number of concurrent calls. Closing it frees every native object it
 * created; closing it again has no effect, and it must not be closed while another thread embeds
 * with it.</p>
 *
 * <p>Both providers support {@code *.onnx} files. This provider has the priority
 * {@value #PRIORITY}, below the default {@code 0} of the {@code onnx} provider, so for an
 * {@code *.onnx} file it is selected only if it is pinned by name, for example with the system
 * property {@code opennlp.provider.opennlp.tools.embeddings.TextEmbedderProvider=openvino}, if
 * the spec has one of the options {@value #DEVICE_OPTION}, {@value #INFERENCE_PRECISION_OPTION}
 * and {@value #LIBRARY_DIR_OPTION}, which the {@code onnx} provider does not support, or if no
 * {@code onnx} provider is available. An IR {@code *.xml} file is supported by this provider
 * alone.</p>
 *
 * <p>{@link #supports(ProviderSpec)} accepts a spec without the {@value #LIBRARY_DIR_OPTION}
 * option only if the OpenVINO C library file is found in the default locations, without loading
 * it; {@link #create(ProviderSpec)} loads it. The library is searched in the directory of the
 * {@value #LIBRARY_DIR_OPTION} option if it is set, and otherwise in the directory named by the
 * environment variable {@code OPENVINO_LIB_DIR}, in {@code runtime/lib/<arch>} below the
 * directory named by the environment variable {@code INTEL_OPENVINO_DIR}, and in the directories
 * of {@code java.library.path}.</p>
 *
 * <p>Warning: Experimental new feature; the API might change in a later release.</p>
 *
 * @since 3.0.0
 */
@Experimental
public final class OpenVinoTextEmbedderProvider implements TextEmbedderProvider {

  /** The name of this provider. */
  public static final String NAME = "openvino";

  /** The priority of this provider, below the default priority of the {@code onnx} provider. */
  public static final int PRIORITY = -10;

  /**
   * The required option that names the vocabulary file, resolved against the directory of the
   * model if it is relative. The file is a plain text vocabulary with one token per line, such as
   * {@code vocab.txt}.
   */
  public static final String VOCABULARY_OPTION = "vocabulary";

  /** The option that lower-cases the text, {@code true} by default or {@code false}. */
  public static final String LOWER_CASE_OPTION = "lowerCase";

  /** The option that selects the pooling, {@code mean} by default or {@code cls}. */
  public static final String POOLING_OPTION = "pooling";

  /** The option that scales vectors to unit length, {@code true} by default or {@code false}. */
  public static final String NORMALIZE_OPTION = "normalize";

  /**
   * The option that sets the maximum number of tokens per input, at least {@code 2},
   * {@value #DEFAULT_MAX_LENGTH} by default.
   */
  public static final String MAX_LENGTH_OPTION = "maxLength";

  /**
   * The option that selects how batches are padded: {@code auto} by default,
   * {@code exact_length}, {@code longest} or {@code max_length}, in any letter case.
   * {@code auto} pads a batch to its longest input if the model has an {@code attention_mask}
   * input and a token output and the vocabulary has a padding token, and runs inputs of equal
   * length together otherwise. Padding needs a padding token and changes the vectors of a model
   * that has no {@code attention_mask} input or whose {@code sentence_embedding} output ignores
   * the mask.
   */
  public static final String PADDING_OPTION = "padding";

  /**
   * The option that names the OpenVINO device, {@value #DEFAULT_DEVICE} by default, for example
   * {@code GPU} or {@code AUTO}. The value is passed to OpenVINO as it is.
   */
  public static final String DEVICE_OPTION = "device";

  /**
   * The option that sets the floating-point precision OpenVINO computes in, its
   * {@code INFERENCE_PRECISION_HINT} property, for example {@code f32}, {@code bf16} or
   * {@code f16}. The value is passed to OpenVINO as it is. If the option is not set, the device
   * decides: the CPU device computes in {@code bf16} on processors with native {@code bf16}
   * support and in {@code f32} otherwise. Set {@code f32} for vectors that match the
   * {@code onnx} provider most closely.
   */
  public static final String INFERENCE_PRECISION_OPTION = "inferencePrecision";

  /**
   * The option that names the directory of the OpenVINO C library, resolved against the working
   * directory if it is relative. If it is set, no other directory is searched, and
   * {@link #supports(ProviderSpec)} accepts the spec without an installation in a default
   * location.
   */
  public static final String LIBRARY_DIR_OPTION = "libraryDir";

  /** The default of {@value #MAX_LENGTH_OPTION}, the BERT position limit. */
  public static final int DEFAULT_MAX_LENGTH = 512;

  /** The default of {@value #DEVICE_OPTION}. */
  public static final String DEFAULT_DEVICE = "CPU";

  private static final String ONNX_SUFFIX = ".onnx";
  private static final String IR_SUFFIX = ".xml";
  private static final String TRUE = "true";
  private static final String FALSE = "false";
  private static final String MEAN = StringUtil.toLowerCase(Pooling.MEAN.name());
  private static final String CLS = StringUtil.toLowerCase(Pooling.CLS.name());
  private static final int MIN_MAX_LENGTH = 2;

  private final NativeLibraryLocator locator;

  /** Creates a provider that searches the default locations of the running process. */
  public OpenVinoTextEmbedderProvider() {
    this(NativeLibraryLocator.system());
  }

  /**
   * @param locator Finds the OpenVINO C library.
   */
  OpenVinoTextEmbedderProvider(final NativeLibraryLocator locator) {
    this.locator = locator;
  }

  /** {@inheritDoc} */
  @Override
  public String name() {
    return NAME;
  }

  /**
   * {@inheritDoc}
   *
   * @return {@value #PRIORITY}, so that the {@code onnx} provider wins for an {@code *.onnx}
   *     file unless this provider is pinned by name.
   */
  @Override
  public int priority() {
    return PRIORITY;
  }

  /**
   * {@inheritDoc}
   *
   * <p>Checks that the JVM has 64-bit addresses, which the OpenVINO bindings assume. Whether
   * OpenVINO is installed is checked by {@link #supports(ProviderSpec)}, since the
   * {@value #LIBRARY_DIR_OPTION} option of a spec can name where it is.</p>
   */
  @Override
  public boolean isAvailable() {
    return ValueLayout.ADDRESS.byteSize() == Long.BYTES;
  }

  /**
   * {@inheritDoc}
   *
   * <p>A spec is supported if its location is a local {@code *.onnx} or {@code *.xml} file, it
   * has no options other than those of this provider, and OpenVINO can be found for it without
   * loading it: a spec with the {@value #LIBRARY_DIR_OPTION} option always, so that
   * {@link #create(ProviderSpec)} reports a library missing from that directory, and a spec
   * without it if the OpenVINO C library file exists in one of the default locations.</p>
   */
  @Override
  public boolean supports(final ProviderSpec spec) {
    ParamChecks.requireNonNullArg(spec, "spec");
    return isWellFormed(spec)
        && (spec.option(LIBRARY_DIR_OPTION, null) != null || locator.locate(null).isPresent());
  }

  /**
   * Checks the location and the option names of a spec.
   *
   * @param spec The spec to check.
   * @return {@code true} if the location is a local {@code *.onnx} or {@code *.xml} file and
   *     every option is one of this provider.
   */
  private static boolean isWellFormed(final ProviderSpec spec) {
    return spec.path().isPresent()
        && (spec.locationEndsWith(ONNX_SUFFIX) || spec.locationEndsWith(IR_SUFFIX))
        && spec.hasOnlyOptions(VOCABULARY_OPTION, LOWER_CASE_OPTION, POOLING_OPTION,
            NORMALIZE_OPTION, MAX_LENGTH_OPTION, PADDING_OPTION, DEVICE_OPTION,
            INFERENCE_PRECISION_OPTION, LIBRARY_DIR_OPTION);
  }

  /**
   * {@inheritDoc}
   *
   * <p>Loads the OpenVINO C library, reads the vocabulary and compiles the model for the
   * device. The returned embedder owns native resources and must be closed. A spec whose
   * location and options {@link #supports(ProviderSpec)} accepts is created even if the library
   * is not found, so that the {@link IOException} names the searched locations.</p>
   *
   * @throws IllegalArgumentException Thrown if {@code spec} is {@code null}, if its location is
   *     not a local {@code *.onnx} or {@code *.xml} file or it has an option of another provider,
   *     if the model is not a regular file, if an option value is invalid, or if padding is
   *     requested and the vocabulary has no padding token.
   * @throws IOException Thrown if the OpenVINO C library cannot be found or loaded, if the
   *     vocabulary cannot be read, or if OpenVINO cannot read or compile the model. The message
   *     names the searched locations or the failed OpenVINO call.
   */
  @Override
  public TextEmbedder create(final ProviderSpec spec) throws IOException {
    if (spec == null || !isWellFormed(spec)) {
      throw new IllegalArgumentException("spec is not supported: " + spec);
    }
    final Path model = spec.path().orElseThrow();
    if (!Files.isRegularFile(model)) {
      throw new IllegalArgumentException("model must be a regular file: " + model);
    }
    final EmbedderSettings settings = settings(spec);
    final WordpieceVocabulary vocabulary =
        WordpieceVocabulary.load(settings.vocabulary(), settings.lowerCase());
    return open(OpenVinoLibrary.load(locateLibrary(settings.libraryDir())), model, vocabulary,
        settings);
  }

  /**
   * Compiles a model with loaded bindings and maps the failures to those of
   * {@link #create(ProviderSpec)}.
   *
   * @param library The OpenVINO bindings.
   * @param model The model file.
   * @param vocabulary The vocabulary.
   * @param settings The options.
   * @return The embedder.
   * @throws InvalidFormatException Thrown if the model does not have the inputs and outputs of a
   *     sentence-transformers model, naming the model.
   * @throws IOException Thrown if an OpenVINO call fails, naming the model, the device and the
   *     call.
   */
  static TextEmbedder open(final OpenVinoLibrary library, final Path model,
      final WordpieceVocabulary vocabulary, final EmbedderSettings settings) throws IOException {
    try {
      return OpenVinoTextEmbedder.open(library, model, vocabulary, settings);
    } catch (final InvalidFormatException e) {
      throw new InvalidFormatException("Cannot use the model " + model + ": " + e.getMessage(), e);
    } catch (final IllegalStateException e) {
      throw new IOException("Cannot load the model " + model + " on the OpenVINO device "
          + settings.device() + ": " + e.getMessage(), e);
    }
  }

  /**
   * Finds the OpenVINO C library.
   *
   * @param libraryDir The directory of the {@value #LIBRARY_DIR_OPTION} option, or {@code null}.
   * @return The library file.
   * @throws IOException Thrown if no candidate exists, naming every searched location.
   */
  Path locateLibrary(final Path libraryDir) throws IOException {
    return locator.locate(libraryDir).orElseThrow(() -> {
      final List<String> searched = new ArrayList<>();
      for (final Path candidate : locator.candidates(libraryDir)) {
        searched.add(candidate.toString());
      }
      return new IOException("Cannot find the OpenVINO C library " + locator.fileName()
          + "; set the " + LIBRARY_DIR_OPTION + " option or the environment variable "
          + NativeLibraryLocator.LIBRARY_DIR_VARIABLE + ", or run the OpenVINO setupvars "
          + "script. Searched: " + searched);
    });
  }

  /**
   * Reads and checks the options of a spec.
   *
   * @param spec A supported spec.
   * @return The options, with defaults for those that are not set.
   * @throws IllegalArgumentException Thrown if an option value is invalid.
   */
  static EmbedderSettings settings(final ProviderSpec spec) {
    final Path model = spec.path().orElseThrow();
    final String vocabulary = spec.option(VOCABULARY_OPTION, null);
    ParamChecks.requireNonBlank(vocabulary, VOCABULARY_OPTION);
    final String device = spec.option(DEVICE_OPTION, DEFAULT_DEVICE);
    ParamChecks.requireNonBlank(device, DEVICE_OPTION);
    final String inferencePrecision = optionalOption(spec, INFERENCE_PRECISION_OPTION);
    final String libraryDir = optionalOption(spec, LIBRARY_DIR_OPTION);
    return new EmbedderSettings(model.toAbsolutePath().getParent().resolve(vocabulary),
        booleanOption(spec, LOWER_CASE_OPTION), poolingOption(spec),
        booleanOption(spec, NORMALIZE_OPTION), maxLengthOption(spec), paddingOption(spec),
        device, inferencePrecision, libraryDir == null ? null : Path.of(libraryDir));
  }

  /**
   * Reads an option without a default.
   *
   * @param spec The spec to read.
   * @param name The name of the option.
   * @return The option value, or {@code null} if the option is not set.
   * @throws IllegalArgumentException Thrown if the option is set to a blank value.
   */
  private static String optionalOption(final ProviderSpec spec, final String name) {
    final String value = spec.option(name, null);
    if (value != null) {
      ParamChecks.requireNonBlank(value, name);
    }
    return value;
  }

  /**
   * Reads a boolean option that is {@code true} unless set to {@code false}.
   *
   * @param spec The spec to read.
   * @param name The name of the option.
   * @return The option value.
   * @throws IllegalArgumentException Thrown if the value is neither {@code true} nor
   *     {@code false}.
   */
  private static boolean booleanOption(final ProviderSpec spec, final String name) {
    final String value = spec.option(name, TRUE);
    if (!TRUE.equals(value) && !FALSE.equals(value)) {
      throw new IllegalArgumentException(name + " must be true or false");
    }
    return TRUE.equals(value);
  }

  /**
   * Reads the {@value #POOLING_OPTION} option.
   *
   * @param spec The spec to read.
   * @return The pooling, {@link Pooling#MEAN} if the option is not set.
   * @throws IllegalArgumentException Thrown if the value is neither {@code mean} nor
   *     {@code cls}.
   */
  private static Pooling poolingOption(final ProviderSpec spec) {
    final String value = spec.option(POOLING_OPTION, MEAN);
    if (MEAN.equals(value)) {
      return Pooling.MEAN;
    }
    if (CLS.equals(value)) {
      return Pooling.CLS;
    }
    throw new IllegalArgumentException(POOLING_OPTION + " must be " + MEAN + " or " + CLS);
  }

  /**
   * Reads the {@value #PADDING_OPTION} option.
   *
   * @param spec The spec to read.
   * @return The padding strategy, {@link PaddingStrategy#AUTO} if the option is not set.
   * @throws IllegalArgumentException Thrown if the value is not the name of a padding strategy.
   */
  private static PaddingStrategy paddingOption(final ProviderSpec spec) {
    final String option = spec.option(PADDING_OPTION, null);
    if (option == null) {
      return PaddingStrategy.AUTO;
    }
    final String value = StringUtil.toLowerCase(option);
    final List<String> names = new ArrayList<>();
    for (final PaddingStrategy padding : PaddingStrategy.values()) {
      final String name = StringUtil.toLowerCase(padding.name());
      if (name.equals(value)) {
        return padding;
      }
      names.add(name);
    }
    throw new IllegalArgumentException(PADDING_OPTION + " must be one of " + names);
  }

  /**
   * Reads the {@value #MAX_LENGTH_OPTION} option.
   *
   * @param spec The spec to read.
   * @return The maximum length, {@value #DEFAULT_MAX_LENGTH} if the option is not set.
   * @throws IllegalArgumentException Thrown if the value is not an integer of at least
   *     {@code 2}.
   */
  private static int maxLengthOption(final ProviderSpec spec) {
    final String value = spec.option(MAX_LENGTH_OPTION, null);
    if (value == null) {
      return DEFAULT_MAX_LENGTH;
    }
    final int maxLength;
    try {
      maxLength = Integer.parseInt(value);
    } catch (final NumberFormatException e) {
      throw new IllegalArgumentException(
          MAX_LENGTH_OPTION + " must be an integer of at least " + MIN_MAX_LENGTH, e);
    }
    if (maxLength < MIN_MAX_LENGTH) {
      throw new IllegalArgumentException(
          MAX_LENGTH_OPTION + " must be an integer of at least " + MIN_MAX_LENGTH);
    }
    return maxLength;
  }
}
