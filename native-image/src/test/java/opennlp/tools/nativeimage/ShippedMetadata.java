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

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * The reachability metadata this add-on ships, read from the class path and parsed as JSON,
 * or other metadata in the same format.
 */
final class ShippedMetadata {

  /** The name the image builder gives the constructors in a {@code methods} list. */
  static final String CONSTRUCTOR = "<init>";

  private static final String NAME = "name";
  private static final String TYPE = "type";

  private final String json;
  private final Map<String, Map<String, Object>> reflection = new TreeMap<>();
  private final List<String> globs = new ArrayList<>();

  private ShippedMetadata(String json) {
    this.json = json;
    final Map<String, Object> root = map(MetadataJson.parse(json), "the document");
    for (Object entry : list(root.get("reflection"), "reflection")) {
      final Map<String, Object> type = map(entry, "a reflection entry");
      final String name = string(type.get(TYPE), TYPE);
      if (reflection.put(name, type) != null) {
        throw new IllegalArgumentException("type " + name + " has two reflection entries");
      }
    }
    for (Object entry : list(root.getOrDefault("resources", List.of()), "resources")) {
      globs.add(string(map(entry, "a resource entry").get("glob"), "glob"));
    }
  }

  /**
   * {@return the metadata file of this add-on, read from the class path}
   *
   * @throws IOException Thrown if the file cannot be read.
   * @throws IllegalStateException Thrown if the file is not on the class path.
   */
  static ShippedMetadata load() throws IOException {
    try (InputStream in = ShippedMetadata.class.getClassLoader()
        .getResourceAsStream(ReachabilityMetadataGenerator.METADATA)) {
      if (in == null) {
        throw new IllegalStateException(ReachabilityMetadataGenerator.METADATA
            + " is not on the class path");
      }
      return new ShippedMetadata(new String(in.readAllBytes(), StandardCharsets.UTF_8));
    }
  }

  /**
   * Reads metadata in the format of the shipped file, such as an example; the resources may be
   * left out.
   *
   * @param json The metadata.
   * @return The metadata.
   * @throws IllegalArgumentException Thrown if {@code json} is not well formed or not metadata.
   */
  static ShippedMetadata parse(String json) {
    return new ShippedMetadata(json);
  }

  /** {@return the file as it is shipped} */
  String json() {
    return json;
  }

  /** {@return the names of the types with a reflection entry, in sorted order} */
  Set<String> types() {
    return reflection.keySet();
  }

  /**
   * @param type The binary name of a type.
   * @return The parameter type names of each constructor registered for {@code type}, empty if
   *         it has none or no entry.
   */
  List<List<String>> constructors(String type) {
    final List<List<String>> constructors = new ArrayList<>();
    for (Object method : list(entry(type).getOrDefault("methods", List.of()), "methods")) {
      final Map<String, Object> m = map(method, "a method");
      if (CONSTRUCTOR.equals(m.get(NAME))) {
        final List<String> parameters = new ArrayList<>();
        for (Object parameter : list(m.get("parameterTypes"), "parameterTypes")) {
          parameters.add(string(parameter, "a parameter type"));
        }
        constructors.add(parameters);
      }
    }
    return constructors;
  }

  /**
   * @param type The binary name of a type.
   * @return The names of the fields registered for {@code type}, empty if it has none or no
   *         entry.
   */
  List<String> fields(String type) {
    final List<String> names = new ArrayList<>();
    for (Object field : list(entry(type).getOrDefault("fields", List.of()), "fields")) {
      names.add(string(map(field, "a field").get(NAME), NAME));
    }
    return names;
  }

  /**
   * @param type The binary name of a type.
   * @return Whether all methods {@code type} declares are registered.
   */
  boolean allDeclaredMethods(String type) {
    return Boolean.TRUE.equals(entry(type).get("allDeclaredMethods"));
  }

  /** {@return the resource globs in the order of the file} */
  List<String> globs() {
    return globs;
  }

  private Map<String, Object> entry(String type) {
    return reflection.getOrDefault(type, Map.of());
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> map(Object value, String what) {
    if (value instanceof Map<?, ?> m) {
      return (Map<String, Object>) m;
    }
    throw new IllegalArgumentException(what + " is not an object: " + value);
  }

  private static List<?> list(Object value, String what) {
    if (value instanceof List<?> l) {
      return l;
    }
    throw new IllegalArgumentException(what + " is not an array: " + value);
  }

  private static String string(Object value, String what) {
    if (value instanceof String s) {
      return s;
    }
    throw new IllegalArgumentException(what + " is not a string: " + value);
  }
}
