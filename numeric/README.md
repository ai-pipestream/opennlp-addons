<!--
Licensed to the Apache Software Foundation (ASF) under one or more
contributor license agreements. See the NOTICE file distributed with
this work for additional information regarding copyright ownership.
The ASF licenses this file to You under the Apache License, Version 2.0
(the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# numeric

Model-free extraction of money amounts, quantities and dates for OpenNLP documents,
published as `org.apache.opennlp.addons:numeric`.

- `CursorMoneyExtractor` reads amounts with a currency symbol, an ISO 4217 code or an
  English currency word, such as `$1.2M`, `USD 100` or `50 euros`, and normalizes them
  to a `BigDecimal` and a currency code. `CursorMoneyExtractor.forRegion(Locale)`
  reads the notation of a region, such as the German `1.234,56 €`.
- `CursorQuantityExtractor` reads numbers with a unit or a percent sign, such as
  `2.5km`, `120 m²` or `45%`, and leaves currency amounts to the money extractor.
- `CursorTemporalExtractor` reads ISO dates, English calendar dates and relative
  expressions such as `yesterday` or `in 3 days`, resolved against a reference date.
- `EcbFxRates` loads an ECB reference rate history CSV, and
  `MoneyConversionAnnotator` converts the amounts of a document with it.
- `NumericPacks` assembles ready-made pipelines, optionally for a region, whose
  `Locale` selects the number notation and the currency symbol defaults.
- `RegionAwareMoneyAnnotator` reads the region ballot of the `geo` module's
  `DocumentRegionAnnotator` and reads the money of a document in the currency and
  notation of the country it speaks from, so `$8` next to Guadalajara is 8 MXN.
  This annotator is why `numeric` depends on `geo`.

Amounts and quantities are read in the decimal digits of every script, with
Unicode spaces, minus and percent signs, currency signs, superscript unit exponents
and fullwidth forms. The manual chapter lists what is read and what is out of scope.

## Documentation

The [numeric extraction chapter](../opennlp-addons-docs/src/docbkx/numeric.xml) of
the add-ons manual describes the extractors, the annotator contracts, the rate table
format and the supported notations, with examples that the module tests check.

## Building

Build and test the module from the repository root:

```sh
mvn -pl numeric -am verify -Dopennlp.forkCount=1
```

The `jmh` profile adds the throughput benchmarks in `src/jmh/java` to the test
sources. Run them with the JMH runner, `org.openjdk.jmh.Main`, on the test class path.

Use exact versions when consuming snapshots; Maven version ranges may select branch
snapshots ahead of releases.
