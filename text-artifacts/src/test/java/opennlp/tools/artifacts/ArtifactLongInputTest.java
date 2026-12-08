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

package opennlp.tools.artifacts;

import java.time.Duration;
import java.util.List;

import org.junit.jupiter.api.Test;

import opennlp.tools.util.Span;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

/**
 * Runs inputs of a million characters through the scans with context checks that look
 * backwards or forwards. Each finishes in well under a second on a linear scan and
 * would take minutes on a quadratic one; the time limit is generous for slow machines.
 */
class ArtifactLongInputTest {

  private static final Duration LIMIT = Duration.ofSeconds(20);

  private static final int SIZE = 1_000_000;

  private static final CursorArtifactDetector ALL =
      new CursorArtifactDetector().withMojibakeSequences().withRepeatedLines(3);

  private static List<TextArtifact> detect(CharSequence text) {
    return assertTimeoutPreemptively(LIMIT, () -> ALL.detect(text));
  }

  private static TextArtifact artifact(int start, int end, String type) {
    return new TextArtifact(new Span(start, end), type);
  }

  /** One run of mojibake a million characters long is one finding. */
  @Test
  void testLongMojibakeRun() {
    final String text = "\u00C3\u00A9".repeat(SIZE / 2);
    assertEquals(List.of(artifact(0, SIZE, TextArtifact.TYPE_MOJIBAKE)), detect(text));
  }

  /** A million lead images with no continuation are not mojibake of either type. */
  @Test
  void testLongRunThatDoesNotDecode() {
    assertEquals(List.of(), detect("\u00C3".repeat(SIZE)));
  }

  /** A quarter million sequence images, each after an accented letter, are as many findings. */
  @Test
  void testManySequencesAfterAccentedLetters() {
    final String text = "\u00E9\u00C3\u00A9 ".repeat(SIZE / 4);
    final List<TextArtifact> found = detect(text);
    assertEquals(SIZE / 4, found.size());
    assertEquals(artifact(1, 3, TextArtifact.TYPE_MOJIBAKE_SEQUENCE), found.get(0));
  }

  /** A zero-width character between letters behind long runs of marks is kept. */
  @Test
  void testZeroWidthBetweenLongRunsOfMarks() {
    final String marks = "\u0301".repeat(SIZE / 2);
    assertEquals(List.of(), detect("a" + marks + "\u200B" + marks + "b"));
  }

  /** Many zero-width characters, each after a run of marks, are each checked once. */
  @Test
  void testManyZeroWidthCharactersBetweenMarks() {
    final String text = ("a" + "\u0301".repeat(98) + "\u200B").repeat(SIZE / 100) + "b";
    assertEquals(List.of(), detect(text));
  }

  /** A long run of zero-width characters, variation selectors or tags is one finding. */
  @Test
  void testLongInvisibleRuns() {
    assertEquals(List.of(artifact(1, 1 + SIZE, TextArtifact.TYPE_ZERO_WIDTH)),
        detect("a" + "\u200B".repeat(SIZE) + "b"));
    assertEquals(List.of(artifact(2, 2 + SIZE, TextArtifact.TYPE_ZERO_WIDTH)),
        detect("\uD83D\uDE00" + "\uDB40\uDD00".repeat(SIZE / 2)));
    assertEquals(List.of(artifact(2, 2 + SIZE, TextArtifact.TYPE_UNICODE_TAG)),
        detect("\uD83C\uDFF4" + "\uDB40\uDC61".repeat(SIZE / 2)));
  }

  /** A hundred thousand identical lines are a hundred thousand findings. */
  @Test
  void testManyRepeatedLines() {
    final String text = "Page 1 of 9\n".repeat(SIZE / 12);
    final List<TextArtifact> found = detect(text);
    assertEquals(SIZE / 12, found.size());
    assertEquals(artifact(12, 23, TextArtifact.TYPE_REPEATED_LINE), found.get(1));
  }

  /** A hundred thousand distinct lines are compared once each. */
  @Test
  void testManyDistinctLines() {
    final StringBuilder text = new StringBuilder();
    for (int i = 0; i < SIZE / 10; i++) {
      text.append("line ");
      for (int n = i; n > 0; n /= 26) {
        text.append((char) ('a' + n % 26));
      }
      text.append('\n');
    }
    assertEquals(List.of(), detect(text));
  }
}
