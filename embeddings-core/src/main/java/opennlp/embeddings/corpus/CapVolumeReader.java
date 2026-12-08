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

package opennlp.embeddings.corpus;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

import opennlp.embeddings.JsonText;
import opennlp.tools.util.InvalidFormatException;
import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.StringUtil;

/**
 * Reads a Caselaw Access Project volume zip ({@code https://static.case.law/us/<N>.zip})
 * into {@link CasePassage passages}.
 *
 * <p>Each {@code json/*.json} entry is one case; each of its opinions is split on
 * newline paragraphs and packed into passages of roughly {@link #TARGET_CHARS}
 * characters without splitting inside a paragraph, so a passage stays a coherent run of
 * argument. A paragraph longer than {@link #HARD_MAX_CHARS} is cut at the last whitespace
 * character before the limit.</p>
 *
 * @since 3.0.0
 */
public final class CapVolumeReader {

  /** The soft passage size: a passage closes once it would grow past this. */
  public static final int TARGET_CHARS = 1200;

  /** The hard cut for a single paragraph longer than any passage should be. */
  public static final int HARD_MAX_CHARS = 2400;

  private static final String ZIP_EXTENSION = ".zip";

  /** Prevents construction of this utility class. */
  private CapVolumeReader() {
  }

  /**
   * {@return whether a file name names a volume zip: a name followed by a {@code .zip}
   * extension in any letter case}
   *
   * @param fileName The file name. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code fileName} is {@code null}.
   */
  public static boolean isVolumeZip(String fileName) {
    ParamChecks.requireNonNullArg(fileName, "fileName");
    // Case-insensitive file systems report the extension in any case.
    return fileName.length() > ZIP_EXTENSION.length()
        && StringUtil.toLowerCase(fileName).endsWith(ZIP_EXTENSION);
  }

  /**
   * Reads every case of one volume zip.
   *
   * @param zip The volume zip file. Its file name without extension is recorded as the
   *            volume. Must not be {@code null}.
   * @return The passages of all opinions, in case and opinion order. Never {@code null}.
   * @throws IOException Thrown if the zip cannot be read.
   * @throws InvalidFormatException Thrown if a case entry is not the expected JSON
   *         shape.
   * @throws IllegalArgumentException Thrown if {@code zip} is {@code null} or has no file name.
   */
  public static List<CasePassage> read(Path zip) throws IOException, InvalidFormatException {
    ParamChecks.requireNonNullArg(zip, "zip");
    if (zip.getFileName() == null) {
      throw new IllegalArgumentException("zip must name a file: " + zip);
    }
    final String fileName = zip.getFileName().toString();
    final String volume = isVolumeZip(fileName)
        ? fileName.substring(0, fileName.length() - ZIP_EXTENSION.length()) : fileName;
    final List<CasePassage> passages = new ArrayList<>();
    try (ZipFile file = new ZipFile(zip.toFile())) {
      final TreeSet<String> names = new TreeSet<>();
      file.stream().map(ZipEntry::getName)
          .filter(n -> n.startsWith("json/") && n.endsWith(".json"))
          .forEach(names::add);
      if (names.isEmpty()) {
        throw new InvalidFormatException("No json/*.json case entries in " + zip);
      }
      for (String name : names) {
        final byte[] bytes;
        try (InputStream in = file.getInputStream(file.getEntry(name))) {
          bytes = in.readAllBytes();
        }
        final String json;
        try {
          json = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException e) {
          throw new InvalidFormatException("Invalid UTF-8 in " + zip + "!" + name, e);
        }
        readCase(json, zip + "!" + name, volume, passages);
      }
    }
    return passages;
  }

  /**
   * Adds the passages from one case object.
   *
   * @param json The case JSON.
   * @param inputName The entry name used in error messages.
   * @param volume The reporter volume.
   * @param passages The destination list.
   * @throws InvalidFormatException Thrown if the case does not have the expected shape.
   */
  private static void readCase(String json, String inputName, String volume,
      List<CasePassage> passages) throws InvalidFormatException {
    if (!(JsonText.parse(json, inputName) instanceof Map<?, ?> caseObject)) {
      throw new InvalidFormatException("Expected a JSON object in " + inputName);
    }
    final Object idValue = caseObject.get("id");
    final String id;
    if (idValue instanceof Long number) {
      id = Long.toString(number);
    } else if (idValue instanceof String string && !StringUtil.isUnicodeBlank(string)) {
      id = string;
    } else {
      throw new InvalidFormatException("Missing or invalid case id in " + inputName);
    }
    final String caseName = caseObject.get("name_abbreviation") instanceof String s ? s : "";
    final String date = caseObject.get("decision_date") instanceof String s ? s : "";
    final String cite = officialCite(caseObject.get("citations"));
    if (!(caseObject.get("casebody") instanceof Map<?, ?> body)
        || !(body.get("opinions") instanceof List<?> opinions)) {
      throw new InvalidFormatException("Missing casebody.opinions in " + inputName);
    }
    for (int opinionIndex = 0; opinionIndex < opinions.size(); opinionIndex++) {
      if (!(opinions.get(opinionIndex) instanceof Map<?, ?> opinion)
          || !(opinion.get("text") instanceof String text)) {
        throw new InvalidFormatException(
            "Opinion " + opinionIndex + " without text in " + inputName);
      }
      final List<String> chunks = passagesOf(text);
      for (int seq = 0; seq < chunks.size(); seq++) {
        passages.add(new CasePassage(id + "-" + opinionIndex + "-" + seq,
            caseName, cite, date, volume, chunks.get(seq)));
      }
    }
  }

  /**
   * Selects the official citation, or the first citation when none is official.
   *
   * @param citations The parsed citations value.
   * @return The selected citation, or an empty string when none is present.
   */
  private static String officialCite(Object citations) {
    if (!(citations instanceof List<?> list)) {
      return "";
    }
    String first = "";
    for (Object entry : list) {
      if (entry instanceof Map<?, ?> citation
          && citation.get("cite") instanceof String cite) {
        if ("official".equals(citation.get("type"))) {
          return cite;
        }
        if (first.isEmpty()) {
          first = cite;
        }
      }
    }
    return first;
  }

  /**
   * Packs newline paragraphs into passages: whole paragraphs up to the soft target,
   * over-long paragraphs cut at the last whitespace character before the hard maximum.
   *
   * @param text The opinion text.
   * @return The packed passages in source order.
   */
  static List<String> passagesOf(String text) {
    final List<String> result = new ArrayList<>();
    final List<String> batch = new ArrayList<>();
    int size = 0;
    int start = 0;
    while (start <= text.length()) {
      int end = text.indexOf('\n', start);
      if (end < 0) {
        end = text.length();
      }
      final String rawParagraph = text.substring(start, end);
      String paragraph = StringUtil.trimUnicodeWhitespace(rawParagraph);
      if (!paragraph.isEmpty()) {
        if (!batch.isEmpty() && size + paragraph.length() > TARGET_CHARS) {
          result.add(String.join(" ", batch));
          batch.clear();
          size = 0;
        }
        while (paragraph.length() > HARD_MAX_CHARS) {
          // A cut at the limit would make the first passage exceed the hard maximum.
          int cut = lastWhitespace(paragraph, HARD_MAX_CHARS - 1);
          if (cut <= 0) {
            cut = HARD_MAX_CHARS;
            if (Character.isHighSurrogate(paragraph.charAt(cut - 1))
                && Character.isLowSurrogate(paragraph.charAt(cut))) {
              // Keep a supplementary character whole; the passage ends one char earlier.
              cut--;
            }
          }
          result.add(paragraph.substring(0, cut));
          paragraph = StringUtil.trimUnicodeWhitespace(paragraph.substring(cut));
        }
        if (!paragraph.isEmpty()) {
          batch.add(paragraph);
          size += paragraph.length() + 1;
        }
      }
      if (end == text.length()) {
        break;
      }
      start = end + 1;
    }
    if (!batch.isEmpty()) {
      result.add(String.join(" ", batch));
    }
    return result;
  }

  /**
   * {@return the index of the last {@link StringUtil#isUnicodeWhitespace(int) whitespace} character at
   * or before {@code from}, or {@code -1} when there is none}
   *
   * @param text The text to search.
   * @param from The last index to consider.
   */
  private static int lastWhitespace(String text, int from) {
    for (int i = Math.min(from, text.length() - 1); i >= 0; i--) {
      if (StringUtil.isUnicodeWhitespace(text.charAt(i))) {
        return i;
      }
    }
    return -1;
  }
}
