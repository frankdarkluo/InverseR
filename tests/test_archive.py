import stat
from zipfile import ZipInfo

import pytest

import inverser.archive as archive_module


@pytest.mark.parametrize(
    "name", ["../escape", "/escape", "a\\b", "C:/escape", "a/./b", "_import/x"]
)
def test_archive_paths_cannot_escape_or_replace_metadata(name):
    with pytest.raises(ValueError, match="Unsafe"):
        archive_module.inspect_members([ZipInfo(name)])


def test_symlink_and_file_directory_conflict_rejected():
    link = ZipInfo("link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError, match="Non-regular"):
        archive_module.inspect_members([link])
    parent, child = ZipInfo("folder"), ZipInfo("folder/file")
    parent.CRC = child.CRC = 0
    with pytest.raises(ValueError, match="conflict"):
        archive_module.inspect_members([parent, child])
