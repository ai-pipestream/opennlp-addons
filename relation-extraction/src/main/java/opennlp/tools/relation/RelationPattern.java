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

package opennlp.tools.relation;

import java.util.List;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * An extraction rule with a dependency path, output relation type, and optional trigger.
 *
 * <p>The path is a whitespace-separated sequence of steps. It is split with
 * {@link StringUtil#splitOnUnicodeWhitespace(CharSequence)}, so every run of Unicode
 * {@code White_Space} separates steps and no-break spaces and other Unicode space
 * separators act like ASCII blanks, whatever whitespace mode the process runs in. A step
 * {@code <label} walks up from the subject's head token over an arc with that relation
 * label; a step {@code >label} walks down toward the object's head token. All up steps
 * precede all down steps. For example, {@code <nsubj >obj} matches a subject and object
 * of the same verb.</p>
 *
 * <p>A label is the rest of the step after its direction marker and is compared exactly
 * with the arc's relation, so labels with subtypes such as {@code nsubj:pass} work. A
 * label cannot contain whitespace or a direction marker, so an arc whose relation
 * contains either is never matched by any pattern.</p>
 *
 * <p>The optional trigger constrains the pivot token, the highest token on the path: the
 * pattern matches only when the pivot's form, lowercased with
 * {@link StringUtil#toLowerCase(CharSequence)}, equals the trigger. Without a trigger the
 * path alone decides. The trigger is not rewritten and must already be lowercased under
 * that mapping, so {@code founded} is accepted and {@code Founded} is rejected.</p>
 *
 * <p>The optional subject and object types constrain the entities a match binds: the
 * pattern matches only when the subject entity's value in the entity layer equals
 * {@code subjectType} and the object entity's value equals {@code objectType}. A
 * {@code null} type matches an entity of any type. Types are compared exactly, as the
 * name finder writes them.</p>
 *
 * @param type The relation type to emit. Must not be {@code null} or blank.
 * @param path The path shape as described above. Must not be {@code null} or blank,
 *             direction markers may appear only at the start of a step, and all up
 *             steps must precede the first down step.
 * @param trigger The required pivot form, or {@code null} for any pivot. Must not be
 *                blank or contain whitespace, since it is matched against a single
 *                token, and must be unchanged by
 *                {@link StringUtil#toLowerCase(CharSequence)}.
 * @param subjectType The required subject entity type, or {@code null} for any type.
 *                    Must not be blank.
 * @param objectType The required object entity type, or {@code null} for any type.
 *                   Must not be blank.
 *
 * @since 3.0.0
 */
public record RelationPattern(String type, String path, String trigger,
    String subjectType, String objectType) {

  /** The step prefix walking up from the subject's head token toward the pivot token. */
  public static final char UP_STEP = '<';

  /** The step prefix walking down from the pivot token toward the object's head token. */
  public static final char DOWN_STEP = '>';

  /**
   * Creates a rule that matches entities of any type.
   *
   * @param type The relation type to emit. Must not be {@code null} or blank.
   * @param path The path shape. Must not be {@code null} or blank, and must be well formed.
   * @param trigger The required pivot form, or {@code null} for any pivot.
   * @throws IllegalArgumentException Thrown if {@code type} or {@code path} is
   *         {@code null} or blank, {@code path} is malformed, or {@code trigger} is
   *         blank, contains whitespace, or is not already lowercased under
   *         {@link StringUtil#toLowerCase(CharSequence)}.
   */
  public RelationPattern(String type, String path, String trigger) {
    this(type, path, trigger, null, null);
  }

  /**
   * Validates the rule.
   *
   * @throws IllegalArgumentException Thrown if {@code type} or {@code path} is
   *         {@code null} or blank, {@code path} is malformed, {@code trigger} is
   *         blank, contains whitespace, or is not already lowercased under
   *         {@link StringUtil#toLowerCase(CharSequence)}, or {@code subjectType} or
   *         {@code objectType} is blank.
   */
  public RelationPattern {
    ParamChecks.requireNonBlank(type, "type");
    ParamChecks.requireNonBlank(path, "path");
    if (trigger != null) {
      if (trigger.isEmpty()) {
        throw new IllegalArgumentException("trigger must not be blank");
      }
      for (int i = 0; i < trigger.length(); ) {
        final int cp = trigger.codePointAt(i);
        if (StringUtil.isUnicodeWhitespace(cp)) {
          throw new IllegalArgumentException("trigger must not contain whitespace,"
              + " since it is matched against a single token: " + trigger);
        }
        i += Character.charCount(cp);
      }
      if (!StringUtil.toLowerCase(trigger).equals(trigger)) {
        throw new IllegalArgumentException("trigger must be lowercased, but was: " + trigger);
      }
    }
    if (subjectType != null && StringUtil.isUnicodeBlank(subjectType)) {
      throw new IllegalArgumentException("subjectType must not be blank");
    }
    if (objectType != null && StringUtil.isUnicodeBlank(objectType)) {
      throw new IllegalArgumentException("objectType must not be blank");
    }
    boolean down = false;
    for (final String step : splitSteps(path)) {
      if (!isValidStep(step)) {
        throw new IllegalArgumentException("not a valid path step: " + step);
      }
      if (step.charAt(0) == DOWN_STEP) {
        down = true;
      } else if (down) {
        throw new IllegalArgumentException(
            "up steps must come before down steps: " + path);
      }
    }
  }

  /**
   * Splits the path into its steps.
   *
   * @return The steps in order, as an unmodifiable list. Never {@code null} and never
   *         empty.
   */
  public List<String> steps() {
    return splitSteps(path);
  }

  /** Returns whether a step has one direction marker followed by a relation label. */
  private static boolean isValidStep(String step) {
    if (step.length() < 2 || (step.charAt(0) != UP_STEP && step.charAt(0) != DOWN_STEP)) {
      return false;
    }
    for (int i = 1; i < step.length(); i++) {
      if (step.charAt(i) == UP_STEP || step.charAt(i) == DOWN_STEP) {
        return false;
      }
    }
    return true;
  }

  /**
   * Splits a path on runs of characters that {@link StringUtil#isUnicodeWhitespace(int)}
   * accepts. Runs of consecutive separators never produce empty steps.
   *
   * @param path The path to split. Must not be {@code null}.
   * @return The whitespace-free steps in order, as an unmodifiable list. Never
   *         {@code null}.
   */
  private static List<String> splitSteps(String path) {
    return List.of(StringUtil.splitOnUnicodeWhitespace(path));
  }
}
