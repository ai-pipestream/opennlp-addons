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

package opennlp.tools.temporal;

import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.List;
import java.util.Set;

import opennlp.tools.document.Document;
import opennlp.tools.document.DocumentAnnotator;
import opennlp.tools.document.LayerKey;
import opennlp.tools.document.Layers;
import opennlp.tools.extraction.MentionLayer;
import opennlp.tools.util.ParamChecks;

/**
 * Extracts calendar mentions from the original document text into {@link #TEMPORALS}.
 *
 * <p>The default mode extracts absolute mentions, selects the first absolute day as
 * the reference date, then extracts again to resolve relative expressions. The final
 * layer contains the results of that second pass. If no reference date is available,
 * the absolute results are used without consulting the system clock.</p>
 *
 * <p>A fixed date supplied to {@link #TemporalAnnotator(TemporalExtractor, LocalDate)}
 * takes precedence over dates in the text and requires one extraction pass.</p>
 *
 * <p>No input layers are required. Each extraction pass must return non-null results
 * in text order, without overlaps, and within the text bounds. The absolute pass is
 * validated before selecting a reference date.</p>
 *
 * @since 3.0.0
 */
public final class TemporalAnnotator implements DocumentAnnotator {

  /**
   * Temporal mentions; each annotation covers one mention and carries its normalized
   * {@link TemporalExpression}.
   */
  public static final LayerKey<TemporalExpression> TEMPORALS =
      Layers.key("temporals", TemporalExpression.class);

  private static final String EXTRACTOR = "extractor";

  private final TemporalExtractor extractor;

  private final MentionLayer<TemporalExpression> layer =
      new MentionLayer<>(TEMPORALS, TemporalExpression::span);

  /** The configured reference date, or {@code null} to select one from the text. */
  private final LocalDate reference;

  /**
   * Initializes the adapter, electing the reference date from each document's own
   * dateline.
   *
   * @param extractor The extractor to delegate to. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code extractor} is {@code null}.
   */
  public TemporalAnnotator(TemporalExtractor extractor) {
    ParamChecks.requireNonNullArg(extractor, EXTRACTOR);
    this.extractor = extractor;
    this.reference = null;
  }

  /**
   * Initializes the adapter with a fixed reference date, for documents whose date is
   * known from metadata rather than from the text.
   *
   * @param extractor The extractor to delegate to. Must not be {@code null}.
   * @param reference The date relative expressions resolve against, used for every
   *                  document and in preference to any dateline in it. Must not be
   *                  {@code null}.
   * @throws IllegalArgumentException Thrown if a parameter is {@code null}.
   */
  public TemporalAnnotator(TemporalExtractor extractor, LocalDate reference) {
    ParamChecks.requireNonNullArg(extractor, EXTRACTOR);
    ParamChecks.requireNonNullArg(reference, "reference");
    this.extractor = extractor;
    this.reference = reference;
  }

  /**
   * {@inheritDoc}
   *
   * <p>Adds validated mentions under {@link #TEMPORALS}.</p>
   *
   * @throws IllegalArgumentException Thrown if the output layer is present, the
   *         extractor returns a null result, null mention, or invalid span sequence,
   *         or the dateline value is not an ISO 8601 date.
   */
  @Override
  public Document annotate(Document document) {
    layer.requireAbsent(document);
    return layer.with(document, resolved(document.text()));
  }

  /**
   * Extracts and checks mentions using a configured or textual reference date.
   *
   * @param text The document text. Must not be {@code null}.
   * @return The checked mentions in text order.
   * @throws IllegalArgumentException Thrown if an extraction result is invalid.
   */
  private List<TemporalExpression> resolved(CharSequence text) {
    if (reference != null) {
      return layer.checked(extractor.extract(text, reference), text.length());
    }
    final List<TemporalExpression> absolute = layer.checked(extractor.extract(text), text.length());
    final LocalDate dateline = dateline(absolute);
    return dateline == null ? absolute
        : layer.checked(extractor.extract(text, dateline), text.length());
  }

  /**
   * Parses the first absolute day mention as a reference date.
   *
   * @param mentions The absolute mentions in text order. Must not be {@code null}.
   * @return The reference date, or {@code null} if no absolute day exists.
   * @throws IllegalArgumentException Thrown if the first absolute day value is not an
   *         ISO 8601 date.
   */
  private LocalDate dateline(List<TemporalExpression> mentions) {
    for (final TemporalExpression mention : mentions) {
      if (mention.granularity() == TemporalExpression.Granularity.DAY
          && mention.origin() == TemporalExpression.Origin.ABSOLUTE) {
        try {
          return LocalDate.parse(mention.value());
        } catch (DateTimeParseException e) {
          throw new IllegalArgumentException("not an ISO 8601 day value at "
              + mention.span() + ": " + mention.value(), e);
        }
      }
    }
    return null;
  }

  /** {@inheritDoc} */
  @Override
  public Set<LayerKey<?>> provides() {
    return Set.of(TEMPORALS);
  }
}
