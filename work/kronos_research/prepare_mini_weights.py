"""Verify the four files used by Engine('mini'). Offline unless --download is explicit."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


# Match engine.PINS without importing torch, the Hub SDK or any model code.
PINS = (
    ("Kronos-mini", "f4e68697d9d5aed55cef5c96aabc3376bcad9f81", {
        "config.json": (225, "70daca2cb11e3a979dd6b8ac12ee08e2aace877acf28f5b8dfb4fe5609736201"),
        "model.safetensors": (16440776, "a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c"),
    }),
    ("Kronos-Tokenizer-2k", "26966d0035065a0cae0ebad7af8ece35bc1fb51c", {
        "config.json": (301, "0b30a443affb03e05a876a083857de9164f899feb7b4d261da02c485c9a3e3b6"),
        "model.safetensors": (15842376, "b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717"),
    }),
)


class HubRedirect(HTTPRedirectHandler):
    """Permit HTTPS redirects to Hugging Face and its file delivery hosts."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if (url.scheme != "https" or url.username is not None or url.port not in (None, 443)
                or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("Unexpected redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def cache_root():
    return Path(os.environ.get("HF_HUB_CACHE", Path.home()/".cache/huggingface/hub")).resolve()


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("Invalid file or size")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")


def fetch(path, url, size, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(HubRedirect())
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(tmp.name)
    try:
        with tmp as out, opener.open(url, timeout=60) as response:
            if response.status != 200:
                raise ValueError("Incomplete response")
            for chunk in iter(lambda: response.read(1024*1024), b""):
                if out.tell() + len(chunk) > size:
                    raise ValueError("Oversized response")
                out.write(chunk)
        verify(staging, size, digest)
        # Publish verified bytes without overwriting a racing writer. Windows
        # rename refuses an existing destination. POSIX rename would replace it.
        if os.name == "nt":
            staging.rename(path)
        else:
            os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def prepare(download=False):
    hub = cache_root()
    missing = []
    invalid = False
    for name, revision, files in PINS:
        for filename, (size, digest) in files.items():
            label = f"NeoQuasar/{name}@{revision}/{filename}"
            path = hub/f"models--NeoQuasar--{name}"/"snapshots"/revision/filename
            try:
                # Standard Hub snapshots may link to verified blobs within this cache.
                if not path.resolve().is_relative_to(hub):
                    raise ValueError("Outside cache")
                if not path.exists() and not path.is_symlink():
                    url = f"https://huggingface.co/NeoQuasar/{name}/resolve/{revision}/{filename}"
                    missing.append((label, path, url, size, digest))
                    print("Missing", label)
                    continue
                verify(path, size, digest)
                print("Verified", label, digest)
            except (OSError, RuntimeError, ValueError) as exc:
                invalid = True
                print("Invalid or unreadable", label, type(exc).__name__, file=sys.stderr)
    if invalid:
        print("Cache check failed. No existing files were changed.", file=sys.stderr)
        return 1
    if missing and not download:
        print("Offline check failed. Use --download to fetch only missing files.", file=sys.stderr)
        return 1
    for label, path, url, size, digest in missing:
        try:
            fetch(path, url, size, digest)
            verify(path, size, digest)
        except Exception as exc:
            # Network exceptions can include signed redirect URLs or local cache paths.
            print("Could not prepare", label, type(exc).__name__, file=sys.stderr)
            return 1
        print("Verified", label, digest)
    print("Kronos-mini and tokenizer ready (4/4 verified).")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--download", action="store_true", help="Download missing pinned files only")
    args = parser.parse_args()
    try:
        sys.exit(prepare(args.download))
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Cannot access Hugging Face cache ({type(error).__name__})")
