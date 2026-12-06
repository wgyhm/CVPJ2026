"""Extract a pinned NVIDIA NVML library inside this project, without installing a driver."""

import gzip
import hashlib
import json
import lzma
import struct
import subprocess
import urllib.request

from amia_data import ROOT, local

VERSION = "595.99.02"
URL = "https://download.nvidia.com/suse/sle15sp6/x86_64/libnvidia-ml-595.99.02-150600.10.1.x86_64.rpm"
PACKAGE_SHA = "806bf7617518557c4336e3b9b18eefa3983ef4c8c95ccf0304152e36ddb2e360"
LIBRARY_SHA = "770e9de75c14b07cce9718b214700b10e6d6866f7383101d6fe530352543b1de"


def main():
    folder = local(ROOT / ".tools/nvml" / VERSION)
    folder.mkdir(parents=True, exist_ok=True)
    archive = local(folder / "libnvidia-ml.rpm")
    if archive.is_file():
        data = archive.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != PACKAGE_SHA:
        raise ValueError("NVIDIA package differs from the verified project snapshot; do not install")
    if not archive.exists():
        archive.write_bytes(data)
    if data[:4] != b"\xed\xab\xee\xdb":
        raise ValueError("Not an RPM archive")

    def header_end(offset):
        if data[offset:offset + 3] != b"\x8e\xad\xe8":
            raise ValueError("Invalid RPM header")
        entries, size = struct.unpack(">II", data[offset + 8:offset + 16])
        return offset + 16 + entries * 16 + size

    signature_end = header_end(96)
    payload = data[header_end((signature_end + 7) // 8 * 8):]
    if payload.startswith(b"\xfd7zXZ"):
        decoded = lzma.decompress(payload)
    elif payload.startswith(b"\x28\xb5\x2f\xfd"):
        decoded = subprocess.run(["zstd", "-q", "-d", "-c"], input=payload,
                                 capture_output=True, check=True).stdout
    elif payload.startswith(b"\x1f\x8b"):
        decoded = gzip.decompress(payload)
    else:
        raise ValueError("Unsupported RPM compression")
    offset, found = 0, []
    while offset < len(decoded):
        header = decoded[offset:offset + 110]
        if header[:6] not in (b"070701", b"070702"):
            raise ValueError("Invalid CPIO header")
        size, name_size = int(header[54:62], 16), int(header[94:102], 16)
        name = decoded[offset + 110:offset + 110 + name_size - 1].decode()
        start = (offset + 110 + name_size + 3) // 4 * 4
        if name == "TRAILER!!!":
            break
        if name.endswith("/libnvidia-ml.so." + VERSION):
            found.append(decoded[start:start + size])
        offset = (start + size + 3) // 4 * 4
    if len(found) != 1 or hashlib.sha256(found[0]).hexdigest() != LIBRARY_SHA:
        raise ValueError("NVML library hash mismatch")
    library = local(folder / ("libnvidia-ml.so." + VERSION))
    if library.exists():
        if hashlib.sha256(library.read_bytes()).hexdigest() != LIBRARY_SHA:
            raise ValueError("Existing project library differs from the pinned asset")
    else:
        temporary = library.with_suffix(".tmp")
        temporary.write_bytes(found[0])
        temporary.replace(library)
    link = folder / "libnvidia-ml.so.1"
    if link.exists():
        if local(link) != library:
            raise ValueError("Unexpected existing NVML link")
    else:
        link.symlink_to(library.name)
    manifest = {"version": VERSION, "url": URL, "package_sha256": PACKAGE_SHA,
                "library_sha256": LIBRARY_SHA, "library": str(library.relative_to(ROOT)),
                "hash_provenance": "Project computed SHA256 of HTTPS download; not an independently supplied NVIDIA checksum",
                "installed_systemwide": False}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
