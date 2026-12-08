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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import opennlp.tools.wordnet.LexicalKnowledgeBase;

/** Builds the small lexicons and exception lists the Morphy tests run against. */
final class MorphyFixtures {

  /** Not instantiable. */
  private MorphyFixtures() {
  }

  /**
   * Builds a WN-LMF lexicon with one synset per entry.
   *
   * @param entries Each entry's written form and WN-LMF part-of-speech code, for example
   *                {@code {"attorney general", "n"}}.
   * @return The lexicon.
   * @throws IOException Thrown if the generated document cannot be read.
   */
  static LexicalKnowledgeBase lexicon(String[]... entries) throws IOException {
    final StringBuilder content = new StringBuilder();
    for (int i = 0; i < entries.length; i++) {
      content.append("<LexicalEntry id=\"e").append(i).append("\"><Lemma writtenForm=\"")
          .append(entries[i][0]).append("\" partOfSpeech=\"").append(entries[i][1])
          .append("\"/><Sense id=\"s").append(i).append("\" synset=\"y").append(i)
          .append("\"/></LexicalEntry>");
    }
    for (int i = 0; i < entries.length; i++) {
      content.append("<Synset id=\"y").append(i).append("\" partOfSpeech=\"")
          .append(entries[i][1]).append("\"/>");
    }
    final String document = "<LexicalResource><Lexicon id=\"m\" label=\"m\" language=\"en\""
        + " version=\"1\">" + content + "</Lexicon></LexicalResource>";
    return WnLmfReader.read(
        new ByteArrayInputStream(document.getBytes(StandardCharsets.UTF_8)), "morphy-fixture");
  }

  /**
   * Writes the four exception lists into a directory and loads them.
   *
   * @param directory The directory to write {@code noun.exc}, {@code verb.exc},
   *                  {@code adj.exc} and {@code adv.exc} into.
   * @param noun      The content of {@code noun.exc}.
   * @param verb      The content of {@code verb.exc}.
   * @param adjective The content of {@code adj.exc}.
   * @param adverb    The content of {@code adv.exc}.
   * @return The loaded exception lists.
   * @throws IOException Thrown if writing or reading a list fails.
   */
  static MorphyExceptions exceptions(Path directory, String noun, String verb, String adjective,
                                     String adverb) throws IOException {
    Files.writeString(directory.resolve("noun.exc"), noun, StandardCharsets.ISO_8859_1);
    Files.writeString(directory.resolve("verb.exc"), verb, StandardCharsets.ISO_8859_1);
    Files.writeString(directory.resolve("adj.exc"), adjective, StandardCharsets.ISO_8859_1);
    Files.writeString(directory.resolve("adv.exc"), adverb, StandardCharsets.ISO_8859_1);
    return MorphyExceptions.load(directory);
  }
}
