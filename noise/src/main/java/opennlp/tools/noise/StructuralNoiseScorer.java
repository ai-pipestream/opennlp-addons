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

package opennlp.tools.noise;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.function.Predicate;

import opennlp.tools.util.ParamChecks;
import opennlp.tools.util.Span;
import opennlp.tools.util.StringUtil;

/**
 * Scores whitespace-delimited tokens of any script using character-pattern heuristics.
 *
 * <p>Each token is trimmed of surrounding punctuation, ASCII or not, and the remaining
 * core is examined when it has at least 3 code points. The structural signals read the
 * core per code point after lowercase mapping:</p>
 * <ul>
 *   <li>a run of 4 equal letters, in any script;</li>
 *   <li>4 or more changes between a letter and a digit in a core of at least 8 code
 *       points, unless the core holds a letter of a script written without spaces between
 *       words: Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar or Tibetan;</li>
 *   <li>U+FFFD REPLACEMENT CHARACTER, which decoders write for bytes they cannot read;</li>
 *   <li>a Latin letter directly next to a Cyrillic letter, as when a look-alike letter of
 *       the other alphabet replaces one in a word;</li>
 *   <li>no vowel among 5 or more letters, a vowel share of at most 0.10 among 8 or more
 *       letters, or 7 consonants in a row. These vowel signals apply only to cores whose
 *       letters are Latin, Greek or Cyrillic.</li>
 * </ul>
 *
 * <p>Letters are the code points {@link Character#isLetter(int)} accepts and digits those
 * {@link Character#isDigit(int)} accepts. A combining mark belongs to the letter before it:
 * it is not a letter and does not end a run, and a letter with a mark differs from the
 * letter without it. Format characters, such as the soft hyphen and the zero width
 * joiner, and the Arabic tatweel are skipped. A Latin, Greek or Cyrillic letter is a vowel
 * when its compatibility decomposition starts with a vowel letter, so accented and
 * fullwidth vowels count. Abjads such as Arabic and Hebrew, abugidas such as Devanagari and
 * Thai, Han, Hangul, and all other scripts, Georgian and Armenian included, get the run and
 * letter-digit signals only.</p>
 *
 * <p>One signal produces {@link NoiseSpan#SEVERITY_DAMAGED}; multiple signals produce
 * {@link NoiseSpan#SEVERITY_GIBBERISH}. Long ASCII tokens in the base64 alphabet with
 * symbols or frequent case changes produce {@link NoiseSpan#SEVERITY_BINARYISH}.</p>
 *
 * <p>Dictionary-accepted words are omitted. For remaining cores of at most 64 code points
 * with no other signal, an OCR substitution producing a dictionary word results in
 * {@link NoiseSpan#SEVERITY_MISSPELLED}. The substitutions are confusions of Latin letters
 * and digits, such as {@code rn} read for {@code m} or {@code 0} for {@code o}, and apply
 * in any script. This category requires a dictionary.</p>
 *
 * <p>Cores shaped like a URL or an e-mail address are skipped: a scheme followed by
 * {@code ://}, a {@code www.} prefix, or a dot-atom local part, a single {@code @} and a
 * dotted domain, optionally in angle brackets.</p>
 *
 * <p>Other technical identifiers can produce false positives. Damaged text with ordinary
 * letter patterns can produce false negatives. Tokens overlapping an exclusion are
 * omitted. Results separated by whitespace are merged unless that whitespace is
 * excluded.</p>
 *
 * <p>The scorer is stateless beyond its dictionary and safe for concurrent use when
 * the dictionary is.</p>
 *
 * @since 3.0.0
 */
public final class StructuralNoiseScorer implements NoiseScorer {

  /** Minimum core length to examine, in code points. */
  private static final int MIN_CORE_LENGTH = 3;

  /** Minimum length for a binary-content result, in ASCII characters. */
  private static final int BINARYISH_MIN_LENGTH = 24;

  /** Core length corresponding to the maximum binary-content score. */
  private static final double BINARYISH_SATURATION_LENGTH = 48.0;

  /** Minimum adjacent case changes in an alphabetic binary-content candidate. */
  private static final int BINARYISH_MIN_CASE_FLIPS = 12;

  /** Minimum case changes for a long alphanumeric token containing digits. */
  private static final int BINARYISH_MIN_ALNUM_CASE_FLIPS = 8;

  /** Minimum consecutive consonants for a structural signal. */
  private static final int CONSONANT_RUN_SIGNAL = 7;

  /** Minimum consecutive repetitions of one letter for a structural signal. */
  private static final int REPEAT_RUN_SIGNAL = 4;

  /** Maximum positive vowel proportion for a structural signal. */
  private static final double LOW_VOWEL_RATIO = 0.10;

  /** A vowelless core needs at least this many letters to raise a signal. */
  private static final int VOWELLESS_MIN_LETTERS = 5;

  /** Minimum letter count for the positive vowel-proportion test. */
  private static final int LOW_VOWEL_MIN_LETTERS = 8;

  /** Minimum letter-digit transitions for a structural signal. */
  private static final int INTERLEAVE_SIGNAL = 4;

  /** Minimum core length for the letter-digit transition test, in code points. */
  private static final int INTERLEAVE_MIN_LENGTH = 8;

  /** Minimum structural signal count for the gibberish category. */
  private static final int GIBBERISH_MIN_SIGNALS = 2;

  /** The signal count at which the gibberish score reaches {@code 1.0}. */
  private static final double GIBBERISH_SATURATION_SIGNALS = 4.0;

  /** The score of a single-signal finding. */
  private static final double DAMAGED_SCORE = 0.5;

  /**
   * The longest core, in code points, that the OCR repair is tried on. Each substitution
   * builds a candidate as long as the core, so the limit keeps the repair linear in the
   * text length.
   */
  private static final int MAX_REPAIR_LENGTH = 64;

  /** The score of a core one confusion repair away from a dictionary word. */
  private static final double MISSPELLED_SCORE = 0.9;

  /**
   * OCR substitutions to try when checking dictionary repairs, as source and replacement.
   */
  private static final String[][] CONFUSIONS = {
      {"rn", "m"}, {"m", "rn"},
      {"vv", "w"}, {"w", "vv"},
      {"cl", "d"},
      {"1", "l"}, {"l", "1"},
      {"0", "o"}, {"o", "0"},
      {"5", "s"},
  };

  /** U+FFFD REPLACEMENT CHARACTER, written by decoders for bytes they cannot read. */
  private static final int REPLACEMENT_CHARACTER = 0xFFFD;

  /** The Arabic tatweel, which stretches the joint between two letters. */
  private static final int TATWEEL = 0x0640;

  /** The scripts whose vowel letters the vowel signals read. */
  private static final Set<Character.UnicodeScript> VOWEL_SCRIPTS = EnumSet.of(
      Character.UnicodeScript.LATIN, Character.UnicodeScript.GREEK,
      Character.UnicodeScript.CYRILLIC);

  /** Scripts written without spaces between words. */
  private static final Set<Character.UnicodeScript> UNSPACED_SCRIPTS = EnumSet.of(
      Character.UnicodeScript.HAN, Character.UnicodeScript.HIRAGANA,
      Character.UnicodeScript.KATAKANA, Character.UnicodeScript.THAI,
      Character.UnicodeScript.LAO, Character.UnicodeScript.KHMER,
      Character.UnicodeScript.MYANMAR, Character.UnicodeScript.TIBETAN);

  /**
   * The lowercase vowel letters: a, e, i, o, u and y, the vowel letters of the
   * International Phonetic Alphabet with the dotless i, the turned e and the Latin iota,
   * the Greek vowels, and the Cyrillic vowels, including the Ukrainian, Kazakh and Old
   * Cyrillic ones.
   */
  private static final String BASE_VOWELS = "aeiouy"
      // IPA vowels from close to open, then the dotless i, the turned e and the iota.
      + "\u026A\u028F\u028A\u0268\u0289\u026F\u0258\u0275\u0264\u0259\u025B\u0153\u025C"
      + "\u025E\u028C\u0254\u00E6\u0250\u0276\u0251\u0252\u00F8\u0131\u01DD\u0269"
      // Greek alpha, epsilon, eta, iota, omicron, upsilon and omega.
      + "\u03B1\u03B5\u03B7\u03B9\u03BF\u03C5\u03C9"
      // Cyrillic a, ie, i, o, u, yeru, e, yu, ya, then the Ukrainian i and ie.
      + "\u0430\u0435\u0438\u043E\u0443\u044B\u044D\u044E\u044F\u0456\u0454"
      // Schwa, barred o, straight u and straight u with stroke, the ligature a ie.
      + "\u04D9\u04E9\u04AF\u04B1\u04D5"
      // Old Cyrillic yat, the yuses, omega, uk, izhitsa, monograph uk, iotified a and e.
      + "\u0463\u0467\u0469\u046B\u046D\u0461\u0479\u0475\uA64B\uA657\u0465";

  /**
   * The Basic Multilingual Plane letters of {@link #VOWEL_SCRIPTS} whose lowercase
   * compatibility decomposition starts with one of {@link #BASE_VOWELS}.
   */
  private static final BitSet VOWELS = vowels();

  private final Predicate<CharSequence> dictionary;

  /** Initializes the scorer without dictionary-based spelling checks. */
  public StructuralNoiseScorer() {
    this.dictionary = null;
  }

  /**
   * Initializes the scorer with a dictionary.
   *
   * @param dictionary Accepts the lowercase form of a known word, as
   *                   {@link StringUtil#toLowerCase(CharSequence)} maps it code point by
   *                   code point: a Greek capital sigma becomes a medial sigma even at the
   *                   end of a word. Must not be {@code null}.
   * @throws IllegalArgumentException Thrown if {@code dictionary} is {@code null}.
   */
  public StructuralNoiseScorer(Predicate<CharSequence> dictionary) {
    this.dictionary = ParamChecks.requireNonNullArg(dictionary, "dictionary");
  }

  /** {@inheritDoc} */
  @Override
  public List<NoiseSpan> score(CharSequence text, Collection<Span> exclude) {
    ParamChecks.requireNonNullArg(text, "text");
    ParamChecks.requireNonNullArg(exclude, "exclude");
    for (final Span span : exclude) {
      if (span == null) {
        throw new IllegalArgumentException("exclude must not contain null");
      }
      if (span.getEnd() > text.length()) {
        throw new IllegalArgumentException("exclude spans must fit within text");
      }
    }
    final Exclusions excluded = new Exclusions(exclude);
    final List<NoiseSpan> findings = new ArrayList<>();
    final int length = text.length();
    int i = 0;
    while (i < length) {
      if (StringUtil.isUnicodeWhitespace(text.charAt(i))) {
        i++;
        continue;
      }
      final int start = i;
      while (i < length && !StringUtil.isUnicodeWhitespace(text.charAt(i))) {
        i++;
      }
      if (!excluded.overlaps(start, i)) {
        final NoiseSpan scored = scoreToken(text, start, i);
        if (scored != null) {
          findings.add(scored);
        }
      }
    }
    excluded.rewind();
    return merge(findings, text, excluded);
  }

  /**
   * Scores one token.
   *
   * @param text The text.
   * @param start The token start.
   * @param end The token end.
   * @return The finding, or {@code null} for a clean token.
   */
  private NoiseSpan scoreToken(CharSequence text, int start, int end) {
    final int coreStart = WordCore.start(text, start, end);
    final int coreEnd = WordCore.end(text, coreStart, end);
    final int coreLength = Character.codePointCount(text, coreStart, coreEnd);
    if (coreLength < MIN_CORE_LENGTH || Addresses.isAddress(text, coreStart, coreEnd)) {
      return null;
    }
    final String core = text.subSequence(coreStart, coreEnd).toString();
    final Span span = new Span(coreStart, coreEnd);
    final String lower = StringUtil.toLowerCase(core);
    if (dictionary != null && dictionary.test(lower)) {
      return null;
    }
    final NoiseSpan binaryish = binaryish(core, span);
    if (binaryish != null) {
      return binaryish;
    }
    final NoiseSpan structural = structural(lower, span);
    if (structural != null) {
      return structural;
    }
    return coreLength <= MAX_REPAIR_LENGTH ? misspelled(lower, span) : null;
  }

  /**
   * Checks the base64 alphabet, token length, and adjacent case changes.
   *
   * @param core The token without surrounding punctuation.
   * @param span The token span.
   * @return The finding, or {@code null}.
   */
  private NoiseSpan binaryish(String core, Span span) {
    if (core.length() < BINARYISH_MIN_LENGTH) {
      return null;
    }
    boolean digit = false;
    boolean symbol = false;
    int caseFlips = 0;
    boolean lastUpper = false;
    boolean lastLetter = false;
    for (int i = 0; i < core.length(); i++) {
      final char c = core.charAt(i);
      final boolean lower = StringUtil.isAsciiLowerCase(c);
      final boolean upper = !lower && StringUtil.isAsciiLetter(c);
      if (StringUtil.isAsciiDigit(c)) {
        digit = true;
      } else if (c == '+' || c == '/' || c == '=') {
        // RFC 4648 section 4: the two symbols and the padding of the base64 alphabet.
        symbol = true;
      } else if (!upper && !lower) {
        return null;
      }
      if ((upper || lower) && lastLetter && upper != lastUpper) {
        caseFlips++;
      }
      lastLetter = upper || lower;
      lastUpper = upper;
    }
    if (symbol || caseFlips >= BINARYISH_MIN_CASE_FLIPS
        || (digit && caseFlips >= BINARYISH_MIN_ALNUM_CASE_FLIPS)) {
      return new NoiseSpan(span, NoiseSpan.SEVERITY_BINARYISH,
          Math.min(1.0, core.length() / BINARYISH_SATURATION_LENGTH));
    }
    return null;
  }

  /**
   * Counts structural signals in a lowercase token, walking it by code point.
   *
   * @param core The lowercase token without surrounding punctuation.
   * @param span The token span.
   * @return The finding, or {@code null}.
   */
  private NoiseSpan structural(String core, Span span) {
    int length = 0;
    int letters = 0;
    int vowels = 0;
    boolean vowelScriptsOnly = true;
    boolean unspaced = false;
    int consonantRun = 0;
    int maxConsonantRun = 0;
    int repeatRun = 1;
    int maxRepeatRun = 1;
    int interleave = 0;
    boolean mixedScripts = false;
    boolean replacement = false;
    boolean lastDigit = false;
    boolean lastLetter = false;
    Character.UnicodeScript lastScript = null;
    int lastFrom = 0;
    int lastTo = 0;
    int from = 0;
    while (from < core.length()) {
      final int codePoint = core.codePointAt(from);
      int to = from + Character.charCount(codePoint);
      length++;
      while (to < core.length()) {
        final int follower = core.codePointAt(to);
        if (!isAttached(follower)) {
          break;
        }
        to += Character.charCount(follower);
        length++;
      }
      if (isAttached(codePoint)) {
        // Marks and format characters at the start of the core have no letter to join.
        from = to;
        continue;
      }
      final boolean letter = Character.isLetter(codePoint);
      final boolean digit = !letter && Character.isDigit(codePoint);
      if (letter) {
        final Character.UnicodeScript script = script(codePoint);
        if (VOWEL_SCRIPTS.contains(script)) {
          letters++;
          if (VOWELS.get(codePoint)) {
            vowels++;
            consonantRun = 0;
          } else {
            consonantRun++;
            maxConsonantRun = Math.max(maxConsonantRun, consonantRun);
          }
        } else {
          consonantRun = 0;
          if (script != Character.UnicodeScript.COMMON
              && script != Character.UnicodeScript.INHERITED) {
            vowelScriptsOnly = false;
            unspaced |= UNSPACED_SCRIPTS.contains(script);
          }
        }
        mixedScripts |= lastLetter && isLatinAndCyrillic(lastScript, script);
        lastScript = script;
      } else {
        consonantRun = 0;
        replacement |= codePoint == REPLACEMENT_CHARACTER;
      }
      if ((letter && lastDigit) || (digit && lastLetter)) {
        interleave++;
      }
      // Repeated digits are round numbers and zero-filled fields, not damage.
      repeatRun = letter && lastLetter && sameLetter(core, lastFrom, lastTo, from, to)
          ? repeatRun + 1 : 1;
      maxRepeatRun = Math.max(maxRepeatRun, repeatRun);
      lastFrom = from;
      lastTo = to;
      lastDigit = digit;
      lastLetter = letter;
      from = to;
    }
    int signals = 0;
    if (vowelScriptsOnly) {
      if (letters >= VOWELLESS_MIN_LETTERS && vowels == 0) {
        signals++;
      }
      if (letters >= LOW_VOWEL_MIN_LETTERS && vowels > 0
          && (double) vowels / letters <= LOW_VOWEL_RATIO) {
        signals++;
      }
      if (maxConsonantRun >= CONSONANT_RUN_SIGNAL) {
        signals++;
      }
    }
    if (maxRepeatRun >= REPEAT_RUN_SIGNAL) {
      signals++;
    }
    if (mixedScripts) {
      signals++;
    }
    if (replacement) {
      signals++;
    }
    if (!unspaced && length >= INTERLEAVE_MIN_LENGTH && interleave >= INTERLEAVE_SIGNAL) {
      signals++;
    }
    if (signals >= GIBBERISH_MIN_SIGNALS) {
      return new NoiseSpan(span, NoiseSpan.SEVERITY_GIBBERISH,
          Math.min(1.0, signals / GIBBERISH_SATURATION_SIGNALS));
    }
    if (signals > 0) {
      return new NoiseSpan(span, NoiseSpan.SEVERITY_DAMAGED, DAMAGED_SCORE);
    }
    return null;
  }

  /**
   * Whether a code point joins the letter before it: a combining mark of general category
   * Mn, Mc or Me, or a code point {@link #isSkipped(int)} accepts.
   *
   * @param codePoint The code point.
   * @return {@code true} for a joining code point.
   */
  private boolean isAttached(int codePoint) {
    if (codePoint < 0x80) {
      return false;
    }
    final int type = Character.getType(codePoint);
    return type == Character.NON_SPACING_MARK || type == Character.COMBINING_SPACING_MARK
        || type == Character.ENCLOSING_MARK || type == Character.FORMAT
        || codePoint == TATWEEL;
  }

  /**
   * Whether a code point is left out when letters are compared: a format character of
   * general category Cf, or the tatweel.
   *
   * @param codePoint The code point.
   * @return {@code true} for a skipped code point.
   */
  private boolean isSkipped(int codePoint) {
    return codePoint >= 0x80
        && (codePoint == TATWEEL || Character.getType(codePoint) == Character.FORMAT);
  }

  /**
   * Compares two letters with their combining marks, ignoring skipped code points.
   *
   * @param core The lowercase core.
   * @param aFrom The start of the first letter.
   * @param aTo The exclusive end of the first letter and its marks.
   * @param bFrom The start of the second letter.
   * @param bTo The exclusive end of the second letter and its marks.
   * @return {@code true} if both hold the same code points in the same order.
   */
  private boolean sameLetter(String core, int aFrom, int aTo, int bFrom, int bTo) {
    int a = skip(core, aFrom, aTo);
    int b = skip(core, bFrom, bTo);
    while (a < aTo && b < bTo) {
      final int codePoint = core.codePointAt(a);
      if (codePoint != core.codePointAt(b)) {
        return false;
      }
      a = skip(core, a + Character.charCount(codePoint), aTo);
      b = skip(core, b + Character.charCount(codePoint), bTo);
    }
    return a == aTo && b == bTo;
  }

  /**
   * Moves past skipped code points.
   *
   * @param core The core.
   * @param from The start.
   * @param to The exclusive end.
   * @return The first index that does not start a skipped code point, or {@code to}.
   */
  private int skip(String core, int from, int to) {
    int i = from;
    while (i < to && isSkipped(core.codePointAt(i))) {
      i += Character.charCount(core.codePointAt(i));
    }
    return i;
  }

  /**
   * Whether two adjacent letters pair Latin with Cyrillic. Latin next to Greek is not
   * counted, as scientific names such as TGF&beta;1 write it.
   *
   * @param previous The script of the first letter.
   * @param next The script of the second letter.
   * @return {@code true} for a Latin and a Cyrillic letter in either order.
   */
  private boolean isLatinAndCyrillic(Character.UnicodeScript previous,
                                     Character.UnicodeScript next) {
    return previous == Character.UnicodeScript.LATIN && next == Character.UnicodeScript.CYRILLIC
        || previous == Character.UnicodeScript.CYRILLIC && next == Character.UnicodeScript.LATIN;
  }

  /**
   * Finds the script of a letter.
   *
   * @param codePoint The letter.
   * @return Its Unicode script.
   */
  private Character.UnicodeScript script(int codePoint) {
    return codePoint < 0x80 ? Character.UnicodeScript.LATIN
        : Character.UnicodeScript.of(codePoint);
  }

  /**
   * Builds {@link #VOWELS} from {@link #BASE_VOWELS}.
   *
   * @return The vowel letters.
   */
  private static BitSet vowels() {
    final BitSet vowels = new BitSet(Character.MAX_VALUE + 1);
    for (int codePoint = 0; codePoint <= Character.MAX_VALUE; codePoint++) {
      if (Character.isLetter(codePoint)
          && VOWEL_SCRIPTS.contains(Character.UnicodeScript.of(codePoint))) {
        final String decomposed = StringUtil.toLowerCase(
            Normalizer.normalize(Character.toString(codePoint), Normalizer.Form.NFKD));
        if (BASE_VOWELS.indexOf(decomposed.codePointAt(0)) >= 0) {
          vowels.set(codePoint);
        }
      }
    }
    return vowels;
  }

  /**
   * Checks whether an OCR substitution produces a dictionary word.
   *
   * @param core The lowercase token without surrounding punctuation.
   * @param span The token span.
   * @return The finding, or {@code null} without a dictionary or a repairing
   *         confusion.
   */
  private NoiseSpan misspelled(String core, Span span) {
    if (dictionary == null) {
      return null;
    }
    final StringBuilder candidate = new StringBuilder(core.length());
    for (final String[] confusion : CONFUSIONS) {
      final String from = confusion[0];
      final String to = confusion[1];
      int at = core.indexOf(from);
      while (at >= 0) {
        candidate.setLength(0);
        candidate.append(core, 0, at).append(to).append(core, at + from.length(), core.length());
        if (dictionary.test(candidate.toString())) {
          return new NoiseSpan(span, NoiseSpan.SEVERITY_MISSPELLED, MISSPELLED_SCORE);
        }
        at = core.indexOf(from, at + 1);
      }
    }
    return null;
  }

  /**
   * Merges results separated by non-excluded whitespace. The highest severity and
   * the maximum score within that severity are used.
   *
   * @param findings The per-token findings in order.
   * @param text The text, to check that only whitespace separates neighbors.
   * @param excluded The excluded regions, rewound.
   * @return The merged findings. Never {@code null}.
   */
  private List<NoiseSpan> merge(List<NoiseSpan> findings, CharSequence text,
      Exclusions excluded) {
    final List<NoiseSpan> merged = new ArrayList<>();
    for (final NoiseSpan finding : findings) {
      if (!merged.isEmpty()) {
        final NoiseSpan previous = merged.get(merged.size() - 1);
        if (onlyWhitespaceBetween(text, previous.span().getEnd(),
            finding.span().getStart())
            && !excluded.overlaps(previous.span().getEnd(), finding.span().getStart())) {
          final String severity = worse(previous.severity(), finding.severity());
          final double score;
          if (previous.severity().equals(finding.severity())) {
            score = Math.max(previous.score(), finding.score());
          } else if (severity.equals(previous.severity())) {
            score = previous.score();
          } else {
            score = finding.score();
          }
          merged.set(merged.size() - 1, new NoiseSpan(
              new Span(previous.span().getStart(), finding.span().getEnd()),
              severity, score));
          continue;
        }
      }
      merged.add(finding);
    }
    return merged;
  }

  /**
   * Whether a region holds only whitespace.
   *
   * @param text The text.
   * @param from The inclusive start.
   * @param to The exclusive end.
   * @return {@code true} if every character in between is whitespace.
   */
  private boolean onlyWhitespaceBetween(CharSequence text, int from, int to) {
    for (int i = from; i < to; i++) {
      if (!StringUtil.isUnicodeWhitespace(text.charAt(i))) {
        return false;
      }
    }
    return true;
  }

  /**
   * Picks the worse of two severities in this scorer's tier order.
   *
   * @param a One severity.
   * @param b The other.
   * @return The worse one.
   */
  private String worse(String a, String b) {
    return rank(a) >= rank(b) ? a : b;
  }

  /**
   * Orders this scorer's tiers.
   *
   * @param severity The severity.
   * @return Its rank, higher is worse; {@code 0} for a tier this scorer does not
   *         report.
   */
  private int rank(String severity) {
    return switch (severity) {
      case NoiseSpan.SEVERITY_BINARYISH -> 4;
      case NoiseSpan.SEVERITY_GIBBERISH -> 3;
      case NoiseSpan.SEVERITY_DAMAGED -> 2;
      case NoiseSpan.SEVERITY_MISSPELLED -> 1;
      default -> 0;
    };
  }

  /**
   * The non-empty excluded spans, sorted and joined where they overlap, read by a cursor
   * that moves forward only. A pass over the text in order therefore tests each exclusion
   * a bounded number of times, whatever the number of tokens.
   */
  private static final class Exclusions {

    private final int[] starts;
    private final int[] ends;
    private int next;

    /**
     * Sorts and joins the exclusions.
     *
     * @param exclude The excluded spans, validated by the caller.
     */
    private Exclusions(Collection<Span> exclude) {
      final Span[] sorted = exclude.stream()
          .filter(span -> span.getStart() < span.getEnd())
          .toArray(Span[]::new);
      Arrays.sort(sorted);
      final int[] joinedStarts = new int[sorted.length];
      final int[] joinedEnds = new int[sorted.length];
      int count = 0;
      for (final Span span : sorted) {
        if (count > 0 && span.getStart() < joinedEnds[count - 1]) {
          joinedEnds[count - 1] = Math.max(joinedEnds[count - 1], span.getEnd());
        } else {
          joinedStarts[count] = span.getStart();
          joinedEnds[count] = span.getEnd();
          count++;
        }
      }
      this.starts = Arrays.copyOf(joinedStarts, count);
      this.ends = Arrays.copyOf(joinedEnds, count);
    }

    /**
     * Tests whether a region intersects an excluded span. Regions must be queried in
     * order of their start until {@link #rewind()} is called.
     *
     * @param start The region start.
     * @param end The exclusive region end.
     * @return {@code true} on any overlap.
     */
    private boolean overlaps(int start, int end) {
      while (next < starts.length && ends[next] <= start) {
        next++;
      }
      return next < starts.length && starts[next] < end;
    }

    /** Moves the cursor back to the first exclusion. */
    private void rewind() {
      next = 0;
    }
  }
}
