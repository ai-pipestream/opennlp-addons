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
package opennlp.embeddings.index;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryNotEmptyException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import opennlp.tools.util.InvalidFormatException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Tests the files shared by the exact and quantized index formats. */
class IndexFilesTest {

  private static final String VECTORS_FILE = "vectors.bin";
  private static final String IDS_FILE = "ids.txt";

  @Test
  void testWriteReadRoundTripPreservesUnicodeIdsAndLeavesNoTemporaryFiles(
      @TempDir Path directory)
      throws IOException {
    files(directory).write(List.of("Alice", "女王"), file -> Files.write(file, new byte[] {1, 2, 3}));

    assertEquals(List.of("Alice", "女王"),
        files(directory).readIds());
    assertNoTemporaryFiles(directory);
  }

  /**
   * Only a line feed or a carriage return ends an id. Other Unicode line terminators and
   * supplementary characters stay inside the id they belong to.
   */
  @Test
  void testIdsKeepOtherLineTerminatorsAndSupplementaryCharacters(@TempDir Path directory)
      throws IOException {
    final List<String> ids =
        List.of("Alice\u2028Queen", "Rabbit\u0085Hole", "Mock\u2029Turtle", "\uD83D\uDC07");
    files(directory).write(ids, file -> Files.write(file, new byte[] {1}));

    assertEquals(ids, files(directory).readIds());
  }

  /** Text files saved with carriage return and line feed endings still read. */
  @Test
  void testReadAcceptsCarriageReturnLineFeedEndings(@TempDir Path directory)
      throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));
    Files.writeString(directory.resolve(IDS_FILE), "Alice\r\nQueen\r\n", StandardCharsets.UTF_8);
    Files.writeString(directory.resolve(IndexFiles.MANIFEST_FILE), "OPENNLP-VECTOR-INDEX-1\r\n"
        + "vectors=" + sha256(directory.resolve(VECTORS_FILE)) + "\r\n"
        + "ids=" + sha256(directory.resolve(IDS_FILE)) + "\r\n", StandardCharsets.US_ASCII);

    assertEquals(List.of("Alice", "Queen"), files(directory).readIds());
  }

  @Test
  void testWriteReplacesAnExistingIndex(@TempDir Path directory) throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));
    files(directory).write(List.of("Queen"), file -> Files.write(file, new byte[] {2, 3}));

    assertEquals(List.of("Queen"), files(directory).readIds());
    assertArrayEquals(new byte[] {2, 3}, Files.readAllBytes(directory.resolve(VECTORS_FILE)));
  }

  @Test
  void testFailedWriteKeepsTheExistingIndexAndRemovesTemporaryFiles(@TempDir Path directory)
      throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));

    final IOException e = assertThrows(IOException.class,
        () -> files(directory).write(List.of("Queen"), file -> {
          Files.write(file, new byte[] {2});
          throw new IOException("test write failure");
        }));

    assertEquals("test write failure", e.getMessage());
    assertEquals(0, e.getSuppressed().length);
    assertEquals(List.of("Alice"), files(directory).readIds());
    assertArrayEquals(new byte[] {1}, Files.readAllBytes(directory.resolve(VECTORS_FILE)));
    assertNoTemporaryFiles(directory);
  }

  /**
   * A temporary file that cannot be deleted after a failed write does not hide the failure: the
   * cleanup error is attached to it as a suppressed exception.
   */
  @Test
  void testACleanupFailureIsSuppressedByTheWriteFailure(@TempDir Path directory)
      throws IOException {
    final IOException e = assertThrows(IOException.class,
        () -> files(directory).write(List.of("Queen"), file -> {
          // A non-empty directory in place of the temporary file cannot be deleted.
          Files.delete(file);
          Files.createDirectories(file.resolve("blocker"));
          throw new IOException("test write failure");
        }));

    assertEquals("test write failure", e.getMessage());
    assertEquals(1, e.getSuppressed().length);
    assertInstanceOf(DirectoryNotEmptyException.class, e.getSuppressed()[0]);
  }

  @Test
  void testReadRejectsChangedVectorData(@TempDir Path directory) throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1, 2, 3}));
    Files.write(directory.resolve(VECTORS_FILE), new byte[] {1, 2, 4});

    assertThrows(InvalidFormatException.class,
        () -> files(directory).readIds());
  }

  @Test
  void testReadRejectsMalformedManifest(@TempDir Path directory) throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));
    Files.writeString(directory.resolve(IndexFiles.MANIFEST_FILE), "not a manifest\n",
        StandardCharsets.US_ASCII);

    assertThrows(InvalidFormatException.class,
        () -> files(directory).readIds());
  }

  @Test
  void testReadRejectsMalformedChecksumLines(@TempDir Path directory) throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));
    final String zeros = "0".repeat(64);
    final List<List<String>> malformedManifests = List.of(
        List.of("OPENNLP-VECTOR-INDEX-1", "vectors=" + zeros),
        List.of("OPENNLP-VECTOR-INDEX-1", "vector=" + zeros, "ids=" + zeros),
        List.of("OPENNLP-VECTOR-INDEX-1", "vectors=" + "A".repeat(64), "ids=" + zeros),
        List.of("OPENNLP-VECTOR-INDEX-1", "vectors=" + "g".repeat(64), "ids=" + zeros));

    for (final List<String> manifest : malformedManifests) {
      Files.write(directory.resolve(IndexFiles.MANIFEST_FILE), manifest,
          StandardCharsets.US_ASCII);
      assertThrows(InvalidFormatException.class,
          () -> files(directory).readIds(), manifest.toString());
    }
  }

  @Test
  void testReadReportsNonAsciiManifestAsInvalidFormat(@TempDir Path directory)
      throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));
    Files.write(directory.resolve(IndexFiles.MANIFEST_FILE), new byte[] {(byte) 0x80});

    assertThrows(InvalidFormatException.class,
        () -> files(directory).readIds());
  }

  @Test
  void testReadReportsMalformedUtf8IdAsInvalidFormat(@TempDir Path directory)
      throws IOException {
    files(directory).write(List.of("Alice"), file -> Files.write(file, new byte[] {1}));
    Files.write(directory.resolve(IDS_FILE), new byte[] {(byte) 0xc3, 0x28});
    writeManifest(directory);

    assertThrows(InvalidFormatException.class,
        () -> files(directory).readIds());
  }

  @Test
  void testReadRejectsBlankId(@TempDir Path directory) throws IOException {
    files(directory).write(List.of(" "), file -> Files.write(file, new byte[] {1}));

    assertThrows(InvalidFormatException.class,
        () -> files(directory).readIds());
  }

  /** An id made of Unicode whitespace only is blank, as an ASCII space is. */
  @ParameterizedTest
  @ValueSource(strings = {"\u00A0", "\u3000", "\u2028"})
  void testReadRejectsUnicodeBlankId(String blank, @TempDir Path directory) throws IOException {
    files(directory).write(List.of(blank), file -> Files.write(file, new byte[] {1}));

    assertThrows(InvalidFormatException.class,
        () -> files(directory).readIds());
  }

  /** Writes a valid manifest for the current data files. */
  private void writeManifest(Path directory) throws IOException {
    Files.write(directory.resolve(IndexFiles.MANIFEST_FILE), List.of(
        "OPENNLP-VECTOR-INDEX-1",
        "vectors=" + sha256(directory.resolve(VECTORS_FILE)),
        "ids=" + sha256(directory.resolve(IDS_FILE))), StandardCharsets.US_ASCII);
  }

  /** Returns the SHA-256 checksum of a test file as lower-case hexadecimal. */
  private String sha256(Path file) throws IOException {
    final MessageDigest digest;
    try {
      digest = MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError(e);
    }
    return HexFormat.of().formatHex(digest.digest(Files.readAllBytes(file)));
  }

  /** Verifies that an index directory contains no unfinished files. */
  private void assertNoTemporaryFiles(Path directory) throws IOException {
    try (Stream<Path> files = Files.list(directory)) {
      assertFalse(files.anyMatch(file -> file.getFileName().toString().endsWith(".tmp")));
    }
  }

  /** {@return the index files of a test directory} */
  private IndexFiles files(Path directory) {
    return new IndexFiles(directory, VECTORS_FILE, IDS_FILE);
  }
}
