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

package opennlp.tools.geo;

import java.util.HashSet;
import java.util.Set;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * The entity type labels an annotator of this package treats as locations. Labels match
 * without regard to case: the configured and the observed labels are both lower-cased
 * per code point through {@link StringUtil#toLowerCase(CharSequence)}, independently of
 * the default locale.
 *
 * <p>Instances are immutable and thread-safe.</p>
 */
@ThreadSafe
final class LocationTypes {

  /** The entity type label treated as a location unless the caller names others. */
  static final String DEFAULT = "location";

  private final Set<String> lowered;

  /**
   * Initializes the label set.
   *
   * @param types The entity type labels treated as locations. Must not be {@code null}
   *              or empty, and no entry may be {@code null} or blank.
   * @throws IllegalArgumentException Thrown if {@code types} is {@code null} or empty, or
   *         contains a {@code null} or blank entry.
   */
  LocationTypes(Set<String> types) {
    ParamChecks.requireNonEmpty(types, "locationTypes");
    final Set<String> labels = new HashSet<>(types.size());
    for (final String type : types) {
      labels.add(StringUtil.toLowerCase(ParamChecks.requireNonBlank(type, "locationTypes entry")));
    }
    this.lowered = Set.copyOf(labels);
  }

  /**
   * Determines whether an entity type label names a location.
   *
   * @param type The entity type label of an annotation. Must not be {@code null}.
   * @return {@code true} if the label is one of the location labels, ignoring case.
   */
  boolean contains(String type) {
    return lowered.contains(StringUtil.toLowerCase(type));
  }
}
