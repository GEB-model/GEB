"""Test the download logic of the GLOPOP-SG data adapter."""

import io
import logging
import zipfile
from pathlib import Path

import pytest

from geb.build.data_catalog import glopop_sg
from geb.build.data_catalog.glopop_sg import GLOPOP_SG

# Contents of the fake archive members per region; the population file holds the
# reversed bytes so the two files of a region differ.
REGION_PAYLOADS: dict[str, bytes] = {
    "REGr1": b"a" * 10_000,
    "REGr2": b"region two grid",
}


class FakeRemoteFile:
    """In-memory stand-in for RemoteFile that counts the range reads."""

    # Shared archive bytes and read log, set by the test before use.
    archive: bytes = b""
    reads: list[tuple[int, int]] = []

    def __init__(self, url: str, logger: logging.Logger) -> None:
        """Open the in-memory archive.

        Args:
            url: URL of the remote file (unused).
            logger: Logger (unused).
        """
        self.size: int = len(self.archive)
        self.pos: int = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move to a new position.

        Args:
            offset: The offset (bytes).
            whence: The reference point (0=start, 1=current, 2=end).

        Returns:
            The new position (bytes).
        """
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        """Return the current position (bytes)."""
        return self.pos

    def seekable(self) -> bool:
        """Return True, the file is seekable."""
        return True

    def read(self, size: int = -1) -> bytes:
        """Read bytes and record the request.

        Args:
            size: Number of bytes to read, -1 for all remaining bytes.

        Returns:
            The bytes read.
        """
        end: int = self.size if size == -1 else self.pos + size
        data: bytes = self.archive[self.pos : end]
        FakeRemoteFile.reads.append((self.pos, len(data)))
        self.pos += len(data)
        return data

    def download_range(
        self,
        start_byte: int,
        end_byte: int,
        destination: Path,
        progress_description: str | None = None,
    ) -> None:
        """Write a byte range to a file and record the request.

        Args:
            start_byte: First byte of the range (inclusive).
            end_byte: End of the range (exclusive).
            destination: File to write the range to.
            progress_description: Label of the progress bar (unused).
        """
        FakeRemoteFile.reads.append((start_byte, end_byte - start_byte))
        destination.write_bytes(self.archive[start_byte:end_byte])


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> GLOPOP_SG:
    """Create a GLOPOP_SG adapter that reads from an in-memory ZIP archive.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory used as the data cache.

    Returns:
        The adapter, with a fake archive holding two regions and an unused member
        between them.
    """
    buffer: io.BytesIO = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        zip_file.writestr(
            "REGr1_grid_nr.tif", REGION_PAYLOADS["REGr1"], zipfile.ZIP_DEFLATED
        )
        zip_file.writestr(
            "synthpop_REGr1_grid.dat.gz",
            REGION_PAYLOADS["REGr1"][::-1],
            zipfile.ZIP_STORED,
        )
        zip_file.writestr("unused.bin", bytes(range(256)) * 50, zipfile.ZIP_DEFLATED)
        zip_file.writestr(
            "REGr2_grid_nr.tif", REGION_PAYLOADS["REGr2"], zipfile.ZIP_DEFLATED
        )
        zip_file.writestr(
            "synthpop_REGr2_grid.dat.gz",
            REGION_PAYLOADS["REGr2"][::-1],
            zipfile.ZIP_DEFLATED,
        )

    FakeRemoteFile.archive = buffer.getvalue()
    FakeRemoteFile.reads = []
    monkeypatch.setattr(glopop_sg, "RemoteFile", FakeRemoteFile)
    monkeypatch.setattr(GLOPOP_SG, "_zip_index_cache", {})
    monkeypatch.setenv("GEB_DATA_ROOT", str(tmp_path))

    data_adapter: GLOPOP_SG = GLOPOP_SG(
        folder="glopop_sg", local_version=1, filename="placeholder", cache="global"
    )
    data_adapter.logger = logging.getLogger("test_glopop_sg")
    return data_adapter.fetch(url="https://example.org/archive.zip")


def test_download_regions_in_one_request(adapter: GLOPOP_SG) -> None:
    """All files of several regions are fetched with a single request."""
    # Build the index first so that only the member downloads are counted.
    adapter._get_zip_index(adapter.url)
    FakeRemoteFile.reads = []

    adapter.download(["REGr1", "REGr2"])

    assert len(FakeRemoteFile.reads) == 1
    for region, payload in REGION_PAYLOADS.items():
        assert (adapter.root / f"{region}_grid_nr.tif").read_bytes() == payload
        assert (
            adapter.root / f"synthpop_{region}_grid.dat.gz"
        ).read_bytes() == payload[::-1]
    # Unrequested members in between are downloaded but not saved.
    assert not (adapter.root / "unused.bin").exists()
    assert not list(adapter.root.glob("*.tmp"))

    # Cached regions are not downloaded again.
    adapter.download(["REGr1", "REGr2"])
    assert len(FakeRemoteFile.reads) == 1


def test_download_splits_on_large_gap(
    adapter: GLOPOP_SG, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Members separated by more than the maximum gap use separate requests."""
    monkeypatch.setattr(GLOPOP_SG, "_MAX_GAP_BYTES", 0)
    adapter._get_zip_index(adapter.url)
    FakeRemoteFile.reads = []

    adapter.download(["REGr1", "REGr2"])

    # The unused member separates the two regions' members.
    assert len(FakeRemoteFile.reads) > 1
    assert (adapter.root / "REGr2_grid_nr.tif").read_bytes() == REGION_PAYLOADS["REGr2"]


def test_download_missing_member(adapter: GLOPOP_SG) -> None:
    """A region that is not in the archive raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        adapter.download(["MISSINGr1"])


def test_decompress_member_detects_corruption(adapter: GLOPOP_SG) -> None:
    """Corrupted member data fails the CRC check."""
    _, info_by_name, end_offset_by_name = adapter._get_zip_index(adapter.url)
    member_name: str = "synthpop_REGr1_grid.dat.gz"
    info: zipfile.ZipInfo = info_by_name[member_name]
    record: bytearray = bytearray(
        FakeRemoteFile.archive[info.header_offset : end_offset_by_name[member_name]]
    )
    # Flip the last byte of the stored data.
    record[-1] ^= 0xFF

    with pytest.raises(OSError, match="CRC mismatch"):
        GLOPOP_SG._decompress_member(info, bytes(record))
