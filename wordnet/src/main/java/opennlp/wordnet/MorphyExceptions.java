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
package opennlp.wordnet;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import opennlp.tools.commons.ThreadSafe;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.wordnet.WordNetPOS;

/**
 * The Morphy exception lists: the per-part-of-speech tables of irregular inflected forms
 * ({@code mice} to {@code mouse}, {@code went} to {@code go}) that the Morphy algorithm
 * consults before its detachment rules.
 *
 * <p>{@link #load(Path)} reads the four {@code *.exc} files ({@code noun.exc},
 * {@code verb.exc}, {@code adj.exc}, {@code adv.exc}), which must all be present, in the WNDB
 * format: one entry per line, the inflected form followed by one or more base forms, space
 * separated, with underscores standing for spaces in multiword entries. The files are read as
 * ISO-8859-1, the encoding the {@code wndb(5WN)} format defines. No exception data is bundled;
 * the caller supplies a directory.</p>
 *
 * <p>Lookups apply the same lemma folding as the WordNet readers. Instances are immutable after
 * loading and safe for concurrent lookups.</p>
 *
 * @since 3.0.0
 */
@ThreadSafe
public final class MorphyExceptions {

  private final Map<WordNetPOS, Map<String, List<String>>> byPos;

  /**
   * Loads the four exception lists of a directory.
   *
   * @param directory The directory holding the lists.
   * @throws InvalidFormatException Thrown if a file is missing or a line is malformed.
   * @throws IOException Thrown if reading a file fails.
   */
  private MorphyExceptions(Path directory) throws IOException {
    final Map<WordNetPOS, Map<String, List<String>>> tables = new EnumMap<>(WordNetPOS.class);
    tables.put(WordNetPOS.NOUN, loadFile(directory, "noun.exc"));
    tables.put(WordNetPOS.VERB, loadFile(directory, "verb.exc"));
    tables.put(WordNetPOS.ADJECTIVE, loadFile(directory, "adj.exc"));
    tables.put(WordNetPOS.ADVERB, loadFile(directory, "adv.exc"));
    this.byPos = tables;
  }

  /**
   * Loads the four exception lists from a directory.
   *
   * @param directory The directory containing {@code noun.exc}, {@code verb.exc},
   *                  {@code adj.exc}, and {@code adv.exc}. Must not be {@code null} and must
   *                  exist.
   * @return The loaded exception lists.
   * @throws IllegalArgumentException Thrown if {@code directory} is {@code null} or not a
   *     directory.
   * @throws InvalidFormatException Thrown if one of the four files is missing or a line is
   *     malformed (fewer than two forms, or a blank form made only of underscores and
   *     whitespace); the message names the file and line.
   * @throws IOException Thrown if reading a file fails.
   */
  public static MorphyExceptions load(Path directory) throws IOException {
    ParamChecks.requireNonNullArg(directory, "directory");
    if (!Files.isDirectory(directory)) {
      throw new IllegalArgumentException(
          "directory does not exist or is not a directory: " + directory);
    }
    return new MorphyExceptions(directory);
  }

  /**
   * Finds the base forms of an irregular inflected form.
   *
   * @param word The inflected form; folded before lookup. Must not be {@code null}.
   * @param pos  The part of speech. Must not be {@code null}.
   * @return The base forms in file order, never {@code null}; empty when the word has no entry.
   * @throws IllegalArgumentException Thrown if {@code word} or {@code pos} is {@code null}.
   */
  public List<String> lookup(String word, WordNetPOS pos) {
    ParamChecks.requireNonNullArg(word, "word");
    ParamChecks.requireNonNullArg(pos, "pos");
    final List<String> lemmas = byPos.get(pos).get(LemmaFolding.fold(word));
    return lemmas == null ? List.of() : lemmas;
  }

  /**
   * Loads one {@code *.exc} file into a folded inflected-form to base-forms map.
   *
   * @param directory The directory holding the file.
   * @param fileName  The exception file name, for example {@code noun.exc}.
   * @return The folded exception entries.
   * @throws InvalidFormatException Thrown if the file is missing or a line is malformed.
   * @throws IOException Thrown if reading the file fails.
   */
  private Map<String, List<String>> loadFile(Path directory, String fileName)
      throws IOException {
    final Path file = directory.resolve(fileName);
    if (!Files.isRegularFile(file)) {
      throw new InvalidFormatException("Missing exception list file: " + file);
    }
    // The exception lists are WNDB files, which wndb(5WN) writes in ISO-8859-1.
    final List<String> lines = Files.readAllLines(file, StandardCharsets.ISO_8859_1);
    final Map<String, List<String>> entries = HashMap.newHashMap(lines.size());
    for (int i = 0; i < lines.size(); i++) {
      final String line = lines.get(i);
      if (line.isEmpty()) {
        continue;
      }
      final List<String> fields = LemmaFolding.splitOnSpaces(line);
      if (fields.size() < 2) {
        throw malformed(fileName, i + 1,
            "expected an inflected form and at least one base form, got: " + line);
      }
      final List<String> folded = new ArrayList<>(fields.size());
      for (final String field : fields) {
        final String form = LemmaFolding.fold(field);
        if (form.isEmpty()) {
          throw malformed(fileName, i + 1, "blank form: " + field);
        }
        folded.add(form);
      }
      // A form listed twice keeps its first entry, matching first-match lookup semantics.
      entries.putIfAbsent(folded.get(0), List.copyOf(folded.subList(1, folded.size())));
    }
    return Map.copyOf(entries);
  }

  /**
   * Builds a malformed-list exception naming the file and line.
   *
   * @param fileName   The exception file name.
   * @param lineNumber The 1-based line number.
   * @param detail     The failure detail.
   * @return The exception to throw.
   */
  private InvalidFormatException malformed(String fileName, int lineNumber, String detail) {
    return new InvalidFormatException(
        "Malformed exception list " + fileName + " at line " + lineNumber + ": " + detail);
  }
}
