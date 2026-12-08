Vocabulary fixtures for the light and minimal stemmers.

Each row is word<TAB>expected-stem. LightStemmerParityTest stems every word
and compares the result with the expected stem.

de-light, de-minimal, es-light, fi-light, fr-light, fr-minimal, hu-light,
it-light, pt-light, ru-light and sv-light pair CLEF vocabulary words with the
stems that the reference implementations of the algorithms give them.
es-minimal pairs Spanish plurals with their singulars. en-minimal samples the
Porter stemmer vocabulary, and sv-minimal the Swedish light vocabulary; their
stems follow the published rules of the S-stemmer and of the Swedish minimal
stemmer. The four Norwegian files are the complete Bokmaal and Nynorsk word
lists written for the Norwegian rules.

Except for the complete Norwegian lists, a fixture holds the first 1500 sorted
pairs whose stem differs from the word and the first 500 sorted pairs whose
stem is the word itself.

The CLEF-derived data is covered by the BSD notice in the stemmer sources and
the distribution LICENSE. The English fixture derives from the Porter
vocabulary covered by the Snowball BSD notice in LICENSE.
