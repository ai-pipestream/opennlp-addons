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

package opennlp.tools.depparse.annotation;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import opennlp.tools.depparse.DependencyParserME;
import opennlp.tools.depparse.DependencySample;
import opennlp.tools.postag.POSTagger;
import opennlp.tools.sentdetect.SentenceDetector;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.util.ObjectStreamUtils;
import opennlp.tools.util.Parameters;
import opennlp.tools.util.Sequence;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;
import opennlp.tools.util.TrainingParameters;

/**
 * Rule-based sentence detector, tokenizer and tagger, and a parser trainer, shared by
 * the tests that run {@link DependencyAnnotator} in a complete document pipeline. They
 * stand in for model-based components so the tests need no model files.
 */
final class TestPipelineComponents {

  /** How often each distinct sample is repeated in a training corpus. */
  private static final int REPETITIONS = 40;

  /**
   * Ends a sentence after every period; the next sentence starts at the next character
   * that is not Unicode whitespace. Trailing text without a period is a sentence too.
   */
  static final SentenceDetector PERIOD_SPLITTER = new SentenceDetector() {

    @Override
    public String[] sentDetect(CharSequence s) {
      throw new UnsupportedOperationException("the pipeline only calls sentPosDetect");
    }

    @Override
    public Span[] sentPosDetect(CharSequence s) {
      final List<Span> spans = new ArrayList<>();
      int start = -1;
      for (int i = 0; i < s.length(); i++) {
        final char c = s.charAt(i);
        if (start < 0 && !StringUtil.isUnicodeWhitespace(c)) {
          start = i;
        }
        if (start >= 0 && c == '.') {
          spans.add(new Span(start, i + 1));
          start = -1;
        }
      }
      if (start >= 0) {
        spans.add(new Span(start, s.length()));
      }
      return spans.toArray(new Span[0]);
    }
  };

  /** Splits on Unicode whitespace and periods and drops both, so tokens are words. */
  static final Tokenizer WORD_TOKENIZER = new Tokenizer() {

    @Override
    public String[] tokenize(String s) {
      throw new UnsupportedOperationException("the pipeline only calls tokenizePos");
    }

    @Override
    public Span[] tokenizePos(String s) {
      final List<Span> spans = new ArrayList<>();
      int start = -1;
      for (int i = 0; i <= s.length(); i++) {
        final boolean boundary = i == s.length()
            || StringUtil.isUnicodeWhitespace(s.charAt(i)) || s.charAt(i) == '.';
        if (boundary && start >= 0) {
          spans.add(new Span(start, i));
          start = -1;
        } else if (!boundary && start < 0) {
          start = i;
        }
      }
      return spans.toArray(new Span[0]);
    }
  };

  private TestPipelineComponents() {
  }

  /**
   * Creates a tagger that looks every token up in a fixed lexicon.
   *
   * @param lexicon The tag of every token the tagger may see.
   * @return A tagger that rejects a token missing from {@code lexicon}.
   */
  static POSTagger lexiconTagger(Map<String, String> lexicon) {
    return new POSTagger() {

      @Override
      public String[] tag(String[] sentence) {
        final String[] tags = new String[sentence.length];
        for (int i = 0; i < sentence.length; i++) {
          final String tag = lexicon.get(sentence[i]);
          if (tag == null) {
            throw new IllegalArgumentException("token is not in the test lexicon: "
                + sentence[i]);
          }
          tags[i] = tag;
        }
        return tags;
      }

      @Override
      public String[] tag(String[] sentence, Object[] additionalContext) {
        return tag(sentence);
      }

      @Override
      public Sequence[] topKSequences(String[] sentence) {
        throw new UnsupportedOperationException("the pipeline only calls tag");
      }

      @Override
      public Sequence[] topKSequences(String[] sentence, Object[] additionalContext) {
        throw new UnsupportedOperationException("the pipeline only calls tag");
      }
    };
  }

  /**
   * Trains a {@link DependencyParserME} that reproduces the given samples. Every sample
   * is repeated and the feature cutoff is zero, so the model memorizes the sentences and
   * parses them the same way on every run.
   *
   * @param samples The distinct training sentences.
   * @return The trained parser.
   * @throws IOException Thrown if training fails.
   */
  static DependencyParserME trainParser(List<DependencySample> samples) throws IOException {
    final List<DependencySample> corpus = new ArrayList<>(samples.size() * REPETITIONS);
    for (int i = 0; i < REPETITIONS; i++) {
      corpus.addAll(samples);
    }
    final TrainingParameters parameters = TrainingParameters.defaultParams();
    parameters.put(Parameters.CUTOFF_PARAM, 0);
    return new DependencyParserME(DependencyParserME.train("eng",
        ObjectStreamUtils.createObjectStream(corpus), parameters));
  }
}
