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
package opennlp.addons.eval.coref;

import java.util.List;
import java.util.Map;

import opennlp.tools.dictionary.Dictionary;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.namefind.DictionaryNameFinder;
import opennlp.tools.namefind.TokenNameFinder;
import opennlp.tools.postag.POSTagger;
import opennlp.tools.util.Sequence;
import opennlp.tools.util.StringList;

/**
 * Model-free stand-ins for the downloaded models, so the fixture tests run the coreference
 * evaluations without them: a tagger that looks words up in a small lexicon and dictionary name
 * finders for the fixture names.
 */
final class CorefStandIns {

  /** The tag of a word the lexicon does not list. */
  static final String DEFAULT_TAG = "NN";

  /** The Penn tags of the fixture words that are not common nouns. */
  static final Map<String, String> LEXICON = Map.ofEntries(
      Map.entry("Mary", "NNP"), Map.entry("Brown", "NNP"), Map.entry("John", "NNP"),
      Map.entry("Smith", "NNP"), Map.entry("Paris", "NNP"), Map.entry("met", "VBD"),
      Map.entry("thanked", "VBD"), Map.entry("visited", "VBD"), Map.entry("smiled", "VBD"),
      Map.entry("barked", "VBD"), Map.entry("was", "VBD"), Map.entry("in", "IN"),
      Map.entry("at", "IN"), Map.entry("because", "IN"), Map.entry("and", "CC"),
      Map.entry("late", "JJ"), Map.entry("She", "PRP"), Map.entry("he", "PRP"),
      Map.entry("him", "PRP"), Map.entry("his", "PRP$"), Map.entry(".", "."),
      Map.entry(",", ","));

  private CorefStandIns() {
  }

  /** Tags each word with its {@link #LEXICON} entry, else {@link #DEFAULT_TAG}. */
  static final class LexiconTagger implements POSTagger {

    /** {@inheritDoc} */
    @Override
    public String[] tag(String[] sentence) {
      final String[] tags = new String[sentence.length];
      for (int i = 0; i < sentence.length; i++) {
        tags[i] = LEXICON.getOrDefault(sentence[i], DEFAULT_TAG);
      }
      return tags;
    }

    /** {@inheritDoc} The context is ignored. */
    @Override
    public String[] tag(String[] sentence, Object[] additionalContext) {
      return tag(sentence);
    }

    /** {@inheritDoc} The one sequence is the lexicon tagging. */
    @Override
    public Sequence[] topKSequences(String[] sentence) {
      return new Sequence[] {new Sequence(List.of(tag(sentence)))};
    }

    /** {@inheritDoc} The context is ignored. */
    @Override
    public Sequence[] topKSequences(String[] sentence, Object[] additionalContext) {
      return topKSequences(sentence);
    }
  }

  /**
   * Builds the entity annotator over dictionary finders, one per type, the way
   * {@link CorefEvalModels#entityAnnotator()} combines the three model finders.
   *
   * @param names The names of each entity type, each name as its tokens.
   * @return The annotator adding the entity layer.
   */
  static DocumentAnnotator entityAnnotator(Map<String, List<String[]>> names) {
    final List<TokenNameFinder> finders = names.entrySet().stream()
        .sorted(Map.Entry.comparingByKey())
        .map(type -> (TokenNameFinder) new DictionaryNameFinder(dictionary(type.getValue()),
            type.getKey()))
        .toList();
    return CorefEvalModels.entityAnnotator(finders);
  }

  /**
   * Builds a dictionary of names.
   *
   * @param names The names, each as its tokens.
   * @return The dictionary.
   */
  private static Dictionary dictionary(List<String[]> names) {
    final Dictionary dictionary = new Dictionary();
    for (final String[] name : names) {
      dictionary.put(new StringList(name));
    }
    return dictionary;
  }
}
