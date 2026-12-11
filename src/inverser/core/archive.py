import stat
from dataclasses import dataclass
from pathlib import PurePosixPath
from zipfile import ZipInfo


@dataclass(frozen=True)
class ArchiveMember:
    path: str
    bytes: int
    compressed_bytes: int
    crc32: int
    directory: bool


def inspect_members(infos: list[ZipInfo]) -> tuple[ArchiveMember, ...]:
    if not infos or len(infos) > 100_000:
        raise ValueError("Archive must contain 1-100000 entries")
    members = []
    paths: dict[str, bool] = {}
    for info in infos:
        name = info.filename.rstrip("/") if info.is_dir() else info.filename
        path = PurePosixPath(name)
        if (
            not name
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or "\x00" in name
            or str(path) != name
            or ":" in path.parts[0]
            or path.parts[0] in ("_import", ".extracting")
        ):
            raise ValueError(f"Unsafe archive member: {info.filename!r}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode) or (
            mode and stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)
        ):
            raise ValueError(f"Non-regular archive entry: {info.filename!r}")
        if info.flag_bits & 1:
            raise ValueError(f"Encrypted archive entry is not supported: {info.filename!r}")
        if name.casefold() in paths:
            raise ValueError(f"Duplicate or case-ambiguous archive path: {info.filename!r}")
        paths[name.casefold()] = info.is_dir()
        members.append(
            ArchiveMember(name, info.file_size, info.compress_size, info.CRC, info.is_dir())
        )
    for member in members:
        for parent in PurePosixPath(member.path).parents:
            if str(parent) != "." and paths.get(str(parent).casefold()) is False:
                raise ValueError(f"File/directory conflict in archive: {member.path}")
    return tuple(members)
