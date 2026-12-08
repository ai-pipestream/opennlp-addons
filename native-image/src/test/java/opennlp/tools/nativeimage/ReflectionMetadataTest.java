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

import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.NodeList;
import org.xml.sax.SAXException;

import opennlp.tools.chunker.ChunkerFactory;
import opennlp.tools.chunker.ChunkerModel;
import opennlp.tools.doccat.BagOfWordsFeatureGenerator;
import opennlp.tools.doccat.DoccatFactory;
import opennlp.tools.doccat.DoccatModel;
import opennlp.tools.doccat.NGramFeatureGenerator;
import opennlp.tools.langdetect.LanguageDetectorFactory;
import opennlp.tools.langdetect.LanguageDetectorModel;
import opennlp.tools.lemmatizer.LemmatizerFactory;
import opennlp.tools.lemmatizer.LemmatizerModel;
import opennlp.tools.ml.AlgorithmType;
import opennlp.tools.ml.model.AbstractModel;
import opennlp.tools.ml.model.DataReader;
import opennlp.tools.ml.model.OnePassDataIndexer;
import opennlp.tools.ml.model.OnePassRealValueDataIndexer;
import opennlp.tools.ml.model.TwoPassDataIndexer;
import opennlp.tools.namefind.BilouCodec;
import opennlp.tools.namefind.BioCodec;
import opennlp.tools.namefind.TokenNameFinderFactory;
import opennlp.tools.namefind.TokenNameFinderModel;
import opennlp.tools.parser.ParserChunkerFactory;
import opennlp.tools.parser.ParserModel;
import opennlp.tools.postag.POSModel;
import opennlp.tools.postag.POSTaggerFactory;
import opennlp.tools.sentdetect.SentenceDetectorFactory;
import opennlp.tools.sentdetect.SentenceModel;
import opennlp.tools.sentiment.EmojiSentimentFactory;
import opennlp.tools.sentiment.SentimentFactory;
import opennlp.tools.sentiment.SentimentModel;
import opennlp.tools.stemmer.snowball.englishStemmer;
import opennlp.tools.stemmer.snowball.finnishStemmer;
import opennlp.tools.stemmer.snowball.germanStemmer;
import opennlp.tools.stemmer.snowball.greekStemmer;
import opennlp.tools.stemmer.snowball.indonesianStemmer;
import opennlp.tools.stemmer.snowball.porterStemmer;
import opennlp.tools.tokenize.BPETokenizerFactory;
import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.Tokenizer;
import opennlp.tools.tokenize.TokenizerFactory;
import opennlp.tools.tokenize.TokenizerModel;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.XmlUtil;
import opennlp.tools.util.ext.ExtensionLoader;
import opennlp.tools.util.jvm.CHMStringInterner;
import opennlp.tools.util.jvm.HMStringInterner;
import opennlp.tools.util.jvm.JvmStringInterner;
import opennlp.tools.util.jvm.NoOpStringInterner;
import opennlp.tools.util.model.ByteArraySerializer;
import opennlp.tools.util.model.DictionarySerializer;
import opennlp.tools.util.model.GenericModelSerializer;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks that the shipped reflection metadata registers what core looks up by name, from the
 * names core itself uses: the classes of every {@link AlgorithmType}, the feature generator
 * factories of the bundled feature descriptors, the model and factory classes, and that every
 * registered member exists.
 */
public class ReflectionMetadataTest {

  private static final List<String> NO_PARAMETERS = List.of();

  private static final String GENERATOR_ELEMENT = "generator";

  private static final String CLASS_ATTRIBUTE = "class";

  /** Feature descriptors core reads from its own jar when a model carries none. */
  private static final List<String> DEFAULT_DESCRIPTORS = List.of(
      "/opennlp/tools/namefind/ner-default-features.xml",
      "/opennlp/tools/postag/pos-default-features.xml");

  private static final String COMPUTE_TASKS =
      "opennlp.tools.ml.maxent.quasinewton.ParallelNegLogLikelihood";

  private static final Map<String, Class<?>> PRIMITIVES = Map.of(
      "boolean", boolean.class, "byte", byte.class, "char", char.class, "short", short.class,
      "int", int.class, "long", long.class, "float", float.class, "double", double.class);

  private static final String ARRAY_SUFFIX = "[]";

  private static final String INSTANCE_FIELD = "INSTANCE";

  private static ShippedMetadata shipped;

  @BeforeAll
  static void load() throws IOException {
    shipped = ShippedMetadata.load();
  }

  @ParameterizedTest(name = "{0}")
  @ValueSource(classes = {SentenceModel.class, TokenizerModel.class, POSModel.class,
      TokenNameFinderModel.class, ChunkerModel.class, LemmatizerModel.class, DoccatModel.class,
      LanguageDetectorModel.class, ParserModel.class, SentimentModel.class})
  void testModelHasItsStreamConstructor(Class<?> model) {
    assertConstructor(model.getName(), List.of(InputStream.class.getName()));
  }

  @ParameterizedTest(name = "{0}")
  @ValueSource(classes = {SentenceModel.class, TokenizerModel.class, POSModel.class,
      TokenNameFinderModel.class, ChunkerModel.class, LemmatizerModel.class, ParserModel.class})
  void testDownloadableModelHasItsPathConstructor(Class<?> model) {
    assertConstructor(model.getName(), List.of(Path.class.getName()));
  }

  @ParameterizedTest(name = "{0}")
  @EnumSource(AlgorithmType.class)
  void testAlgorithmHasItsTrainerReaderAndWriter(AlgorithmType algorithm) {
    assertConstructor(algorithm.getTrainerClazz(), NO_PARAMETERS);
    assertConstructor(algorithm.getReaderClazz(), List.of(DataReader.class.getName()));
    assertConstructor(algorithm.getWriterClazz(),
        List.of(AbstractModel.class.getName(), DataOutputStream.class.getName()));
  }

  static Stream<String> defaultFeatureGenerators()
      throws IOException, SAXException {
    final List<String> factories = new ArrayList<>();
    for (String descriptor : DEFAULT_DESCRIPTORS) {
      final Document document;
      try (InputStream in = ReflectionMetadataTest.class.getResourceAsStream(descriptor)) {
        assertNotNull(in, descriptor + " is not on the class path");
        document = XmlUtil.createDocumentBuilder().parse(in);
      }
      final NodeList generators = document.getElementsByTagName(GENERATOR_ELEMENT);
      for (int i = 0; i < generators.getLength(); i++) {
        factories.add(((Element) generators.item(i)).getAttribute(CLASS_ATTRIBUTE));
      }
    }
    assertFalse(factories.isEmpty(), "the default descriptors name no generator");
    return factories.stream().distinct();
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("defaultFeatureGenerators")
  void testDefaultFeatureGeneratorHasItsConstructor(String factory) {
    assertConstructor(factory, NO_PARAMETERS);
  }

  @ParameterizedTest(name = "{0}")
  @ValueSource(classes = {
      // tool factories a model manifest names
      SentenceDetectorFactory.class, TokenizerFactory.class, BPETokenizerFactory.class,
      POSTaggerFactory.class, TokenNameFinderFactory.class, ChunkerFactory.class,
      ParserChunkerFactory.class, LemmatizerFactory.class, DoccatFactory.class,
      LanguageDetectorFactory.class, SentimentFactory.class, EmojiSentimentFactory.class,
      // sequence codecs a name finder model names
      BioCodec.class, BilouCodec.class,
      // document categorizer feature generators a model names
      BagOfWordsFeatureGenerator.class, NGramFeatureGenerator.class,
      // artifact serializers a model manifest names
      ByteArraySerializer.class, DictionarySerializer.class, GenericModelSerializer.class,
      // data indexers the training parameters name
      OnePassDataIndexer.class, TwoPassDataIndexer.class, OnePassRealValueDataIndexer.class,
      // string interners the opennlp.interner.class system property names
      CHMStringInterner.class, HMStringInterner.class, JvmStringInterner.class,
      NoOpStringInterner.class})
  void testExtensionHasItsNoArgumentConstructor(Class<?> extension) {
    assertConstructor(extension.getName(), NO_PARAMETERS);
  }

  @ParameterizedTest(name = "{0}")
  @ValueSource(strings = {"NegLLComputeTask", "GradientComputeTask"})
  void testComputeTaskHasTheConstructorTheTrainerLooksUp(String task) {
    assertConstructor(COMPUTE_TASKS + "$" + task, List.of(COMPUTE_TASKS, int.class.getName(),
        int.class.getName(), int.class.getName(), double[].class.getTypeName()));
  }

  @ParameterizedTest(name = "{0}")
  @ValueSource(classes = {finnishStemmer.class, indonesianStemmer.class})
  void testStemmerRoutinesAreRegistered(Class<?> stemmer) {
    assertTrue(shipped.allDeclaredMethods(stemmer.getName()),
        stemmer.getName() + " finds its routines through method handles");
  }

  @ParameterizedTest(name = "{0}")
  @ValueSource(classes = {englishStemmer.class, porterStemmer.class, germanStemmer.class,
      greekStemmer.class})
  void testStemmerWithoutRoutineLookupsIsNotRegistered(Class<?> stemmer) {
    // SnowballStemmer creates its programs directly, so only a routine lookup needs metadata
    assertFalse(shipped.types().contains(stemmer.getName()),
        stemmer.getName() + " finds no routine through a method handle");
  }

  static Stream<Arguments> singletonTokenizers() {
    return Stream.of(Arguments.of(WhitespaceTokenizer.class, WhitespaceTokenizer.INSTANCE),
        Arguments.of(SimpleTokenizer.class, SimpleTokenizer.INSTANCE));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("singletonTokenizers")
  void testSingletonHasItsInstanceFieldRegistered(Class<?> singleton, Tokenizer instance) {
    // the constructor is private, so ExtensionLoader reads the INSTANCE field instead
    assertSame(instance, ExtensionLoader.instantiateExtension(Tokenizer.class, singleton.getName()));
    assertTrue(shipped.fields(singleton.getName()).contains(INSTANCE_FIELD),
        singleton.getName() + " needs its " + INSTANCE_FIELD + " field registered, found "
            + shipped.fields(singleton.getName()));
  }

  static Stream<String> registeredTypes() {
    return shipped.types().stream();
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("registeredTypes")
  void testRegisteredMembersExist(String type) throws ClassNotFoundException {
    final Class<?> clazz = resolve(type);
    for (List<String> parameters : shipped.constructors(type)) {
      final Class<?>[] types = new Class<?>[parameters.size()];
      for (int i = 0; i < types.length; i++) {
        types[i] = resolve(parameters.get(i));
      }
      assertDoesNotThrow(() -> clazz.getDeclaredConstructor(types),
          type + " has no constructor " + parameters);
    }
    for (String field : shipped.fields(type)) {
      assertDoesNotThrow(() -> clazz.getDeclaredField(field), type + " has no field " + field);
    }
  }

  private static void assertConstructor(String type, List<String> parameters) {
    assertTrue(shipped.constructors(type).contains(parameters),
        type + " needs its constructor " + parameters + " registered, found "
            + shipped.constructors(type));
  }

  /**
   * @param name A type name as the metadata spells it: a binary class name, a primitive type
   *             or either followed by {@code []}.
   * @return The class.
   * @throws ClassNotFoundException Thrown if no such class is on the class path.
   */
  private static Class<?> resolve(String name) throws ClassNotFoundException {
    if (name.endsWith(ARRAY_SUFFIX)) {
      return resolve(name.substring(0, name.length() - ARRAY_SUFFIX.length())).arrayType();
    }
    final Class<?> primitive = PRIMITIVES.get(name);
    return primitive != null ? primitive
        : Class.forName(name, false, ReflectionMetadataTest.class.getClassLoader());
  }
}
