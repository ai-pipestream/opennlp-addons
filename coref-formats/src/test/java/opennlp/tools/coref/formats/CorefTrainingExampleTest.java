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

package opennlp.tools.coref.formats;

import java.io.File;
import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import opennlp.tools.coref.CorefAnnotator;
import opennlp.tools.coref.CorefMention;
import opennlp.tools.coref.CorefModel;
import opennlp.tools.coref.CorefTrainer;
import opennlp.tools.document.Annotation;
import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.formats.conllu.ConlluTagset;
import opennlp.tools.util.FilterObjectStream;
import opennlp.tools.util.MarkableFileInputStreamFactory;
import opennlp.tools.util.ObjectStream;
import opennlp.tools.util.Span;

/**
 * Runs the code the coreference chapter of the manual shows for reading CoNLL-U
 * coreference data and for training, saving and loading a ranking model. The data is
 * {@code news.conllu}, two short news documents with {@code Entity} brackets.
 */
public class CorefTrainingExampleTest {

  @TempDir
  private Path directory;

  /** The sample documents in CoNLL-U with {@code Entity} brackets. */
  private File conlluFile() throws URISyntaxException {
    return new File(CorefTrainingExampleTest.class.getResource("news.conllu").toURI());
  }

  /**
   * Stands in for a name finder: marks every occurrence of a known name with its type,
   * which is all the entity layer the coreference annotator reads.
   */
  private static final class KnownNamesAnnotator implements DocumentAnnotator {

    private static final Map<String, String> NAMES = Map.of("Anna Berg", "person",
        "Nordic Bank", "organization", "Tom Lind", "person", "Orion Labs", "organization");

    @Override
    public Document annotate(Document document) {
      final String text = document.text().toString();
      final List<Annotation<String>> entities = new ArrayList<>();
      for (final Map.Entry<String, String> name : NAMES.entrySet()) {
        for (int at = text.indexOf(name.getKey()); at >= 0;
            at = text.indexOf(name.getKey(), at + 1)) {
          entities.add(new Annotation<>(new Span(at, at + name.getKey().length()),
              name.getValue()));
        }
      }
      entities.sort((a, b) -> a.span().compareTo(b.span()));
      return document.with(Layers.ENTITIES, entities);
    }

    @Override
    public Set<LayerKey<?>> provides() {
      return Set.of(Layers.ENTITIES);
    }
  }

  /** Renders the chains of a layer as the text of their mentions, in chain order. */
  private static List<List<String>> chains(Document document,
      List<Annotation<CorefMention>> layer) {
    final List<List<String>> chains = new ArrayList<>();
    for (final Annotation<CorefMention> mention : layer) {
      while (chains.size() <= mention.value().chain()) {
        chains.add(new ArrayList<>());
      }
      chains.get(mention.value().chain()).add(document.text().subSequence(
          mention.span().getStart(), mention.span().getEnd()).toString());
    }
    return chains;
  }

  /** The manual shows this code for reading the gold chains of a CoNLL-U file. */
  @Test
  void testReadingExample() throws IOException, URISyntaxException {
    File conlluFile = conlluFile();

    ObjectStream<Document> documents = new ConlluCorefDocumentStream(
        new MarkableFileInputStreamFactory(conlluFile), ConlluTagset.U);
    Document document = documents.read();
    List<Annotation<CorefMention>> gold = document.get(CorefAnnotator.GOLD_CHAINS);
    documents.close();

    Assertions.assertEquals("Anna Berg joined Nordic Bank.\nShe leads its lending team.",
        document.text().toString());
    Assertions.assertEquals(List.of(List.of("Anna Berg", "She"), List.of("Nordic Bank", "its")),
        chains(document, gold));
    Assertions.assertEquals(List.of("PROPN", "PROPN", "VERB", "PROPN", "PROPN", "PUNCT"),
        document.get(Layers.POS_TAGS).stream().limit(6).map(Annotation::value).toList());
  }

  /**
   * The manual shows this code for training a ranking model on CoNLL-U documents, saving
   * it, and resolving a document with the loaded model. The document resolved here is
   * the second sample document with its entities.
   */
  @Test
  void testTrainingExample() throws IOException, URISyntaxException {
    File conlluFile = conlluFile();
    DocumentAnnotator entityAnnotator = new KnownNamesAnnotator();
    Path modelPath = directory.resolve("coref.bin");
    Document document;
    try (ObjectStream<Document> sample = new ConlluCorefDocumentStream(
        new MarkableFileInputStreamFactory(conlluFile), ConlluTagset.U)) {
      sample.read();
      document = entityAnnotator.annotate(sample.read());
    }

    ObjectStream<Document> gold = new ConlluCorefDocumentStream(
        new MarkableFileInputStreamFactory(conlluFile), ConlluTagset.U);
    ObjectStream<Document> training = new FilterObjectStream<Document, Document>(gold) {
      @Override
      public Document read() throws IOException {
        Document document = samples.read();
        return document == null ? null : entityAnnotator.annotate(document);
      }
    };
    CorefModel model = CorefTrainer.trainRanking("eng", training, new CorefAnnotator());
    training.close();
    model.serialize(modelPath);

    CorefAnnotator annotator = new CorefAnnotator(new CorefModel(modelPath));
    Document resolved = annotator.annotate(document);

    Assertions.assertTrue(model.isRanking());
    Assertions.assertEquals(List.of(List.of("Tom Lind", "He"), List.of("Orion Labs", "it")),
        chains(resolved, resolved.get(CorefAnnotator.CHAINS)));
  }
}
