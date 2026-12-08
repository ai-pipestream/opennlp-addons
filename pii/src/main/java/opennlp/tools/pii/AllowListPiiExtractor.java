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

package opennlp.tools.pii;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import opennlp.tools.util.ParamChecks;

/**
 * Drops the mentions of a delegate extractor that an allow list permits.
 *
 * <p>A mention is dropped when any of the lists {@link PiiAllowList#allows allows} it.
 * The remaining mentions keep the delegate's order. Wrap a {@link CompositePiiExtractor}
 * or a pack from {@link PiiPacks} to suppress known values across all of its
 * detectors.</p>
 *
 * <p>Thread safety follows the delegate; the lists are immutable.</p>
 *
 * @since 3.0.0
 */
public final class AllowListPiiExtractor implements PiiExtractor {

  /** The delegate, with its results validated before filtering. */
  private final PiiExtraction delegate;
  private final List<PiiAllowList> lists;

  /**
   * Initializes an extractor that filters a delegate's mentions.
   *
   * @param delegate The extractor whose mentions are filtered. Must not be {@code null}.
   * @param lists The allow lists. Must not be {@code null} or empty or contain
   *              {@code null}.
   * @throws IllegalArgumentException Thrown if {@code delegate} is {@code null}, or
   *         {@code lists} is {@code null}, empty, or contains {@code null}.
   */
  public AllowListPiiExtractor(PiiExtractor delegate, PiiAllowList... lists) {
    ParamChecks.requireNonNullArg(delegate, "delegate");
    ParamChecks.requireNonNullArg(lists, "lists");
    ParamChecks.requireNonEmpty(Arrays.asList(lists), "lists");
    for (final PiiAllowList list : lists) {
      ParamChecks.requireNonNullArg(list, "list");
    }
    this.delegate = new PiiExtraction(delegate);
    this.lists = List.of(lists);
  }

  /**
   * {@inheritDoc}
   *
   * @throws IllegalArgumentException Thrown if {@code text} is {@code null}, or the delegate
   *         returns a null result, a null mention or a mention outside the input text.
   */
  @Override
  public List<PiiMention> extract(CharSequence text) {
    ParamChecks.requireNonNullArg(text, "text");
    final List<PiiMention> mentions = delegate.extract(text);
    final List<PiiMention> kept = new ArrayList<>(mentions.size());
    for (final PiiMention mention : mentions) {
      if (!allowed(mention, text)) {
        kept.add(mention);
      }
    }
    return kept;
  }

  /**
   * Tests whether any of the lists allows a mention.
   *
   * @param mention The mention.
   * @param text The text the mention was found in.
   * @return {@code true} if the mention is dropped.
   */
  private boolean allowed(PiiMention mention, CharSequence text) {
    for (final PiiAllowList list : lists) {
      if (list.allows(mention, text)) {
        return true;
      }
    }
    return false;
  }
}
