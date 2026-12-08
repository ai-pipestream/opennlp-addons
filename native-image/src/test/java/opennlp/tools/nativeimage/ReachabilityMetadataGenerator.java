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

package opennlp.tools.nativeimage;

import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.Constructor;
import java.lang.reflect.Modifier;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import opennlp.tools.commons.Trainer;
import opennlp.tools.doccat.FeatureGenerator;
import opennlp.tools.entitylinker.EntityLinker;
import opennlp.tools.ml.maxent.GISTrainer;
import opennlp.tools.ml.model.AbstractModel;
import opennlp.tools.ml.model.AbstractModelReader;
import opennlp.tools.ml.model.AbstractModelWriter;
import opennlp.tools.ml.model.DataIndexer;
import opennlp.tools.ml.model.DataReader;
import opennlp.tools.ml.model.SequenceClassificationModel;
import opennlp.tools.ml.naivebayes.NaiveBayesTrainer;
import opennlp.tools.ml.perceptron.PerceptronTrainer;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.util.BaseToolFactory;
import opennlp.tools.util.SequenceCodec;
import opennlp.tools.util.featuregen.GeneratorFactory;
import opennlp.tools.util.jvm.StringInterner;
import opennlp.tools.util.model.ArtifactSerializer;
import opennlp.tools.util.model.BaseModel;

/**
 * Builds the reachability metadata this add-on ships, from the OpenNLP jars on the class path.
 * <p>
 * Core creates classes by the name a model, a feature descriptor or the training parameters
 * give, so the generator inspects every concrete class under {@code opennlp/} in those jars and
 * registers for reflection:
 * <ul>
 *   <li>the no-argument constructor of a class ExtensionLoader can create, and its static
 *       {@value #INSTANCE_FIELD} field when that constructor is not accessible;</li>
 *   <li>the constructors looked up by their parameter types, of model readers, model writers
 *       and model classes;</li>
 *   <li>the constructors of the compute tasks of the parallel quasi-Newton trainer;</li>
 *   <li>all declared methods of a Snowball stemmer that finds its routines through method
 *       handles.</li>
 * </ul>
 * The resources core reads by a computed name are listed in {@link #RESOURCE_GLOBS}.
 * Run {@link #main(String[])} to rewrite the file after a core upgrade; ReachabilityMetadataTest
 * fails until the shipped file matches.
 */
public final class ReachabilityMetadataGenerator {

  static final String METADATA =
      "META-INF/native-image/org.apache.opennlp.addons/native-image/reachability-metadata.json";

  /** Resources core reads by a name computed at run time. */
  static final List<String> RESOURCE_GLOBS = List.of(
      "opennlp/tools/namefind/ner-default-features.xml",
      "opennlp/tools/postag/pos-default-features.xml",
      "opennlp/tools/stopword/*.txt",
      "opennlp/tools/tokenize/uax29/*.txt",
      "opennlp/tools/util/normalizer/*.txt",
      "opennlp/tools/util/opennlp.version");

  /**
   * Types ExtensionLoader creates through their no-argument constructor, from a class name in a
   * model manifest (tool factories, artifact serializers, sequence codecs, the document
   * categorizer feature generators and the sentiment tokenizer), a feature descriptor (feature
   * generator factories), the training parameters (trainers, data indexers), the entity linker
   * properties or the {@code opennlp.interner.class} system property (string interners).
   */
  private static final List<Class<?>> NO_ARG_TYPES = List.of(
      BaseToolFactory.class, ArtifactSerializer.class, SequenceCodec.class,
      FeatureGenerator.class, EntityLinker.class, Trainer.class, Tokenizer.class,
      GeneratorFactory.AbstractXmlFeatureGeneratorFactory.class, StringInterner.class,
      DataIndexer.class);

  /**
   * The static field ExtensionLoader reads when the no-argument constructor of a class it
   * creates is not accessible, as for a singleton.
   */
  private static final String INSTANCE_FIELD = "INSTANCE";

  /**
   * Constructors looked up by their parameter types: GenericModelReader and GenericModelWriter
   * create the reader and writer the algorithm of a model names, and the model resolver and
   * DownloadUtil create model classes from a stream or a file.
   */
  private static final Map<Class<?>, List<Class<?>[]>> TYPED_CONSTRUCTORS = Map.of(
      AbstractModelReader.class, List.<Class<?>[]>of(new Class<?>[] {DataReader.class}),
      AbstractModelWriter.class, List.<Class<?>[]>of(
          new Class<?>[] {AbstractModel.class, DataOutputStream.class}),
      BaseModel.class, List.<Class<?>[]>of(new Class<?>[] {InputStream.class},
          new Class<?>[] {Path.class}));

  /** Jars to scan, each named by a class it contains. */
  private static final List<Class<?>> JARS = List.of(
      BaseToolFactory.class, SequenceClassificationModel.class, AbstractModel.class,
      GISTrainer.class, PerceptronTrainer.class, NaiveBayesTrainer.class);

  private static final String CLASS_SUFFIX = ".class";
  private static final String SNOWBALL_PROGRAM = "opennlp.tools.stemmer.snowball.SnowballProgram";
  /** ParallelNegLogLikelihood creates subclasses of this type through their constructor. */
  private static final String COMPUTE_TASK =
      "opennlp.tools.ml.maxent.quasinewton.ParallelNegLogLikelihood$ComputeTask";

  private ReachabilityMetadataGenerator() {
  }

  /**
   * Rewrites the metadata file under the given resource directory.
   *
   * @param args The resource directory to write into, {@code src/main/resources} when absent.
   * @throws IOException Thrown if a jar cannot be read or the file cannot be written.
   * @throws URISyntaxException Thrown if a jar location is not a valid file URI.
   */
  public static void main(String[] args) throws IOException, URISyntaxException {
    final Path target = Path.of(args.length > 0 ? args[0] : "src/main/resources").resolve(METADATA);
    Files.writeString(target, generate(), StandardCharsets.UTF_8);
    System.out.println("wrote " + target.toAbsolutePath());
  }

  /** {@return the metadata JSON for the OpenNLP jars on the class path} */
  static String generate() throws IOException, URISyntaxException {
    final List<String> entries = new ArrayList<>();
    for (String name : classNames()) {
      final Class<?> clazz;
      try {
        clazz = Class.forName(name, false, ReachabilityMetadataGenerator.class.getClassLoader());
      } catch (ClassNotFoundException | LinkageError e) {
        // a class whose optional dependency is not on the class path cannot be created
        // by core either, so it needs no metadata
        continue;
      }
      if (clazz.isInterface() || Modifier.isAbstract(clazz.getModifiers())) {
        continue;
      }
      final List<List<String>> constructors = new ArrayList<>();
      final List<String> fields = new ArrayList<>();
      if (NO_ARG_TYPES.stream().anyMatch(type -> type.isAssignableFrom(clazz))) {
        final Constructor<?> noArgument = addConstructor(clazz, constructors, new Class<?>[0]);
        if (noArgument != null && !isAccessible(noArgument) && declaresInstanceField(clazz)) {
          fields.add(INSTANCE_FIELD);
        }
      }
      for (Map.Entry<Class<?>, List<Class<?>[]>> e : TYPED_CONSTRUCTORS.entrySet()) {
        if (e.getKey().isAssignableFrom(clazz)) {
          for (Class<?>[] parameters : e.getValue()) {
            addConstructor(clazz, constructors, parameters);
          }
        }
      }
      if (clazz.getSuperclass() != null && COMPUTE_TASK.equals(clazz.getSuperclass().getName())) {
        for (Constructor<?> c : clazz.getDeclaredConstructors()) {
          addConstructor(clazz, constructors, c.getParameterTypes());
        }
      }
      final boolean allDeclaredMethods = looksUpSnowballRoutines(clazz);
      if (!constructors.isEmpty() || !fields.isEmpty() || allDeclaredMethods) {
        entries.add(entry(name, constructors.stream().distinct().toList(), fields,
            allDeclaredMethods));
      }
    }
    return toJson(entries);
  }

  /**
   * @param constructor A constructor of a class ExtensionLoader creates.
   * @return Whether ExtensionLoader, which is in another package, may call it.
   */
  private static boolean isAccessible(Constructor<?> constructor) {
    return Modifier.isPublic(constructor.getModifiers())
        && Modifier.isPublic(constructor.getDeclaringClass().getModifiers());
  }

  /**
   * @param clazz The class to inspect.
   * @return Whether {@code clazz} declares a static field named {@value #INSTANCE_FIELD}.
   */
  private static boolean declaresInstanceField(Class<?> clazz) {
    return Arrays.stream(clazz.getDeclaredFields()).anyMatch(
        f -> INSTANCE_FIELD.equals(f.getName()) && Modifier.isStatic(f.getModifiers()));
  }

  /**
   * A Snowball stemmer whose tables name routines holds a {@link MethodHandles.Lookup} in a
   * static field and passes it to each table entry, which finds the routine through
   * {@link MethodHandles.Lookup#findVirtual}. Every other stemmer is created and run without
   * reflection.
   *
   * @param clazz The class to inspect.
   * @return Whether {@code clazz} is a Snowball stemmer that looks up its own routines.
   */
  private static boolean looksUpSnowballRoutines(Class<?> clazz) {
    return extendsSnowballProgram(clazz) && Arrays.stream(clazz.getDeclaredFields()).anyMatch(
        f -> Modifier.isStatic(f.getModifiers()) && f.getType() == MethodHandles.Lookup.class);
  }

  /**
   * @param clazz The class to inspect.
   * @return Whether {@code clazz} is a Snowball stemmer.
   */
  private static boolean extendsSnowballProgram(Class<?> clazz) {
    for (Class<?> c = clazz.getSuperclass(); c != null; c = c.getSuperclass()) {
      if (SNOWBALL_PROGRAM.equals(c.getName())) {
        return true;
      }
    }
    return false;
  }

  /**
   * Records the parameter type names of a constructor when the class declares it.
   *
   * @param clazz The class to inspect.
   * @param found Receives the parameter type names of each constructor found.
   * @param parameters The parameter types of the wanted constructor.
   * @return The constructor, or {@code null} if {@code clazz} does not declare it.
   */
  private static Constructor<?> addConstructor(Class<?> clazz, List<List<String>> found,
      Class<?>[] parameters) {
    final Constructor<?> constructor;
    try {
      constructor = clazz.getDeclaredConstructor(parameters);
    } catch (NoSuchMethodException e) {
      return null;
    }
    found.add(Arrays.stream(parameters).map(Class::getTypeName).toList());
    return constructor;
  }

  /**
   * {@return the locations of the OpenNLP jars the metadata covers, a jar file or a class
   * directory each}
   *
   * @throws URISyntaxException Thrown if a jar location is not a valid file URI.
   */
  static List<Path> scannedJars() throws URISyntaxException {
    final List<Path> locations = new ArrayList<>();
    for (Class<?> anchor : JARS) {
      locations.add(Path.of(anchor.getProtectionDomain().getCodeSource().getLocation().toURI()));
    }
    return locations;
  }

  /**
   * Lists the binary names of all classes under {@code opennlp/} in the scanned jars.
   *
   * @return The distinct names in sorted order.
   * @throws IOException Thrown if a jar cannot be read.
   * @throws URISyntaxException Thrown if a jar location is not a valid file URI.
   */
  private static List<String> classNames() throws IOException, URISyntaxException {
    final List<String> names = new ArrayList<>();
    for (Path location : scannedJars()) {
      if (Files.isDirectory(location)) {
        collect(location, names);
      } else {
        try (FileSystem jar = FileSystems.newFileSystem(location, Map.of())) {
          collect(jar.getPath("/"), names);
        }
      }
    }
    return names.stream().distinct().sorted().toList();
  }

  /**
   * Adds the binary names of the classes under {@code root/opennlp} to {@code names}.
   *
   * @param root The root of a jar file system or a class directory.
   * @param names Receives the class names.
   * @throws IOException Thrown if the tree cannot be walked.
   */
  private static void collect(Path root, List<String> names) throws IOException {
    final Path opennlp = root.resolve("opennlp");
    if (!Files.isDirectory(opennlp)) {
      return;
    }
    try (Stream<Path> files = Files.walk(opennlp)) {
      files.map(p -> root.relativize(p).toString())
          .filter(n -> n.endsWith(CLASS_SUFFIX) && !n.endsWith("module-info.class"))
          .map(n -> n.substring(0, n.length() - CLASS_SUFFIX.length()).replace('/', '.'))
          .forEach(names::add);
    }
  }

  /**
   * Renders the reflection entry of one type.
   *
   * @param type The binary name of the type.
   * @param constructors The parameter type names of the registered constructors.
   * @param fields The names of the registered fields.
   * @param allDeclaredMethods Whether all methods the type declares are registered.
   * @return The entry, on one line.
   */
  private static String entry(String type, List<List<String>> constructors, List<String> fields,
      boolean allDeclaredMethods) {
    final StringBuilder entry = new StringBuilder("    {\"type\": \"").append(type).append('"');
    if (!constructors.isEmpty()) {
      final List<String> methods = new ArrayList<>();
      for (List<String> parameters : constructors) {
        final String types = parameters.isEmpty() ? ""
            : "\"" + String.join("\", \"", parameters) + "\"";
        methods.add("{\"name\": \"<init>\", \"parameterTypes\": [" + types + "]}");
      }
      entry.append(", \"methods\": [").append(String.join(", ", methods)).append(']');
    }
    if (!fields.isEmpty()) {
      entry.append(", \"fields\": [").append(String.join(", ", fields.stream()
          .map(f -> "{\"name\": \"" + f + "\"}").toList())).append(']');
    }
    if (allDeclaredMethods) {
      entry.append(", \"allDeclaredMethods\": true");
    }
    return entry.append('}').toString();
  }

  /**
   * Renders the metadata: the reflection entries in the given order, followed by the resource
   * globs.
   *
   * @param entries The reflection entries, one line each.
   * @return The JSON document.
   */
  private static String toJson(List<String> entries) {
    final StringBuilder json = new StringBuilder();
    json.append("{\n  \"comment\": \"GraalVM native image metadata for the OpenNLP core jars, ")
        .append("generated by ReachabilityMetadataGenerator.\",\n  \"reflection\": [\n");
    json.append(String.join(",\n", entries)).append("\n  ],\n  \"resources\": [\n");
    json.append(String.join(",\n", RESOURCE_GLOBS.stream()
        .map(g -> "    {\"glob\": \"" + g + "\"}").toList()));
    return json.append("\n  ]\n}\n").toString();
  }
}
