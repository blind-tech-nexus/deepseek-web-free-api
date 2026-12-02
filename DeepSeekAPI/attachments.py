#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
DeepSeek API - Provides an unofficial API for DeepSeek by reverse-engineering its web interface.
Copyright (C) 2025 smkttl

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

---------------------------------------------------------------------------
Attachment helpers for the OpenAI-compatible server.

DeepSeek's web chat accepts attachments in two ways:

1. native upload via `POST /api/v0/file/upload_file`, referenced by the ids in
   `ref_file_ids` of the completion payload (images, PDF and Office documents
   are parsed server side), and
2. plain text in the prompt.

This module resolves the attachment shapes that OpenAI and Anthropic clients
send (data URLs, remote URLs, uploaded file ids, base64 documents) into bytes,
and provides a stdlib-only text extraction fallback for deployments where the
native upload is unavailable (for example when `wasmtime` is missing).
'''

import base64
import hashlib
import html
import io
import ipaddress
import mimetypes
import os
import re
import socket
import time
import uuid
import zipfile
from urllib.parse import urlparse

import requests

# --------------------------------------------------------------------------- #
# Limits (mirroring the documented DeepSeek limits)
# --------------------------------------------------------------------------- #

MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_DOCUMENT_BYTES = 100 * 1024 * 1024
MAX_TEXT_BYTES = 32 * 1024 * 1024
MAX_DOWNLOAD_BYTES = int(os.environ.get("DEEPSEEK_MAX_DOWNLOAD_BYTES", str(MAX_DOCUMENT_BYTES)))
DOWNLOAD_TIMEOUT = float(os.environ.get("DEEPSEEK_DOWNLOAD_TIMEOUT", "30"))

IMAGE_MIME_TYPES = (
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
)

# Extensions DeepSeek parses server side.
DOCUMENT_EXTENSIONS = frozenset(
    {"pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx", "epub", "mobi", "rtf", "odt"}
)

TEXT_EXTENSIONS = frozenset(
    {
        "txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "ndjson", "xml",
        "yaml", "yml", "toml", "ini", "cfg", "conf", "log", "html", "htm", "css",
        "scss", "less", "js", "jsx", "mjs", "cjs", "ts", "tsx", "py", "pyi", "rb",
        "go", "rs", "java", "kt", "kts", "swift", "c", "h", "cc", "cpp", "hpp",
        "cxx", "hh", "cs", "php", "pl", "lua", "r", "jl", "scala", "sh", "bash",
        "zsh", "fish", "ps1", "bat", "sql", "graphql", "gql", "proto", "dockerfile",
        "makefile", "cmake", "gradle", "env", "tex", "bib", "srt", "vtt", "diff",
        "patch", "gitignore", "editorconfig", "properties", "vue", "svelte",
    }
)


class AttachmentError(ValueError):
    '''Raised when an attachment cannot be resolved into bytes.'''


# --------------------------------------------------------------------------- #
# MIME handling
# --------------------------------------------------------------------------- #

def _extension(filename):
    if not filename:
        return ""
    base = os.path.basename(str(filename)).lower()
    if "." not in base:
        return base if base in TEXT_EXTENSIONS else ""
    return base.rsplit(".", 1)[-1]


def sniff_mime(data, filename=""):
    '''Detect a MIME type from the file signature, falling back to the name.'''
    head = bytes(data[:16]) if data else b""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if head.startswith(b"PK\x03\x04"):
        ext = _extension(filename)
        return {
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "epub": "application/epub+zip",
            "odt": "application/vnd.oasis.opendocument.text",
        }.get(ext, "application/zip")
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return "application/msword"

    guessed, _encoding = mimetypes.guess_type(str(filename or ""))
    if guessed:
        return guessed
    try:
        data.decode("utf-8")
        return "text/plain"
    except (UnicodeDecodeError, AttributeError):
        return "application/octet-stream"


def is_image_mime(mime):
    return str(mime or "").lower() in IMAGE_MIME_TYPES


def is_image_file(data, filename=""):
    return is_image_mime(sniff_mime(data, filename))


def max_bytes_for(mime, filename=""):
    if is_image_mime(mime):
        return MAX_IMAGE_BYTES
    ext = _extension(filename)
    if ext in DOCUMENT_EXTENSIONS:
        return MAX_DOCUMENT_BYTES
    return MAX_TEXT_BYTES


# --------------------------------------------------------------------------- #
# Byte sources
# --------------------------------------------------------------------------- #

def decode_data_url(value):
    '''Decode `data:<mime>;base64,<payload>` into `(bytes, mime)`.'''
    text = str(value or "")
    if not text.startswith("data:"):
        raise AttachmentError("Not a data URL.")
    header, _, payload = text[5:].partition(",")
    if ";base64" not in header.lower():
        raise AttachmentError("Only base64 data URLs are supported.")
    mime = header.split(";", 1)[0].strip() or None
    try:
        raw = base64.b64decode(payload, validate=False)
    except (ValueError, TypeError) as exc:
        raise AttachmentError(f"Invalid base64 payload: {exc}") from exc
    return raw, mime


def decode_base64(value):
    text = str(value or "").strip()
    if text.startswith("data:"):
        return decode_data_url(text)
    try:
        return base64.b64decode(text, validate=False), None
    except (ValueError, TypeError) as exc:
        raise AttachmentError(f"Invalid base64 payload: {exc}") from exc


def _host_is_public(host):
    '''Reject loopback/private/link-local targets (basic SSRF protection).'''
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        address = info[4][0]
        try:
            parsed = ipaddress.ip_address(address)
        except ValueError:
            return False
        if (
            parsed.is_private
            or parsed.is_loopback
            or parsed.is_link_local
            or parsed.is_reserved
            or parsed.is_multicast
            or parsed.is_unspecified
        ):
            return False
    return True


def download_url(url, timeout=None, max_bytes=None):
    '''Download an http(s) URL with a hard size cap.'''
    parsed = urlparse(str(url or ""))
    if parsed.scheme not in ("http", "https"):
        raise AttachmentError("Only http(s) file URLs are supported.")
    allow_private = os.environ.get("DEEPSEEK_ALLOW_PRIVATE_URLS", "") == "1"
    if not allow_private and not _host_is_public(parsed.hostname):
        raise AttachmentError(
            f"Refusing to fetch '{parsed.hostname}': only public hosts are allowed "
            "(set DEEPSEEK_ALLOW_PRIVATE_URLS=1 to override)."
        )

    limit = int(max_bytes or MAX_DOWNLOAD_BYTES)
    try:
        with requests.get(
            url, stream=True, timeout=timeout or DOWNLOAD_TIMEOUT,
            headers={"accept": "*/*"},
        ) as response:
            if response.status_code != 200:
                raise AttachmentError(f"HTTP {response.status_code} while downloading the file.")
            declared = response.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > limit:
                raise AttachmentError(
                    f"File is larger than the {limit} byte limit."
                )
            buffer = io.BytesIO()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                buffer.write(chunk)
                if buffer.tell() > limit:
                    raise AttachmentError(f"File is larger than the {limit} byte limit.")
            return buffer.getvalue()
    except requests.RequestException as exc:
        raise AttachmentError(f"Download failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #

_TAG_RE = re.compile(r"<[^>]+>")
_XML_TEXT_RE = re.compile(r"<(?:\w+:)?t[^>]*>(.*?)</(?:\w+:)?t>", re.S)


def _strip_xml_markup(xml):
    '''Turn an OOXML/HTML fragment into readable plain text.'''
    text = re.sub(r"</(?:w:p|a:p|text:p|p)>", "\n", xml)
    text = re.sub(r"<(?:w:br|a:br)\s*/>", "\n", text)
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_docx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [name for name in archive.namelist() if name == "word/document.xml"]
        if not names:
            return None
        return _strip_xml_markup(archive.read(names[0]).decode("utf-8", "replace"))


def _extract_pptx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        slides = sorted(
            name for name in archive.namelist()
            if re.match(r"ppt/slides/slide\d+\.xml$", name)
        )
        if not slides:
            return None
        parts = []
        for name in slides:
            parts.append(_strip_xml_markup(archive.read(name).decode("utf-8", "replace")))
        return "\n\n".join(part for part in parts if part.strip())


def _extract_xlsx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            xml = archive.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            shared = [html.unescape(item) for item in _XML_TEXT_RE.findall(xml)]
        sheets = sorted(
            name for name in archive.namelist()
            if re.match(r"xl/worksheets/sheet\d+\.xml$", name)
        )
        if not sheets:
            return "\n".join(shared) if shared else None
        rows = []
        for name in sheets:
            xml = archive.read(name).decode("utf-8", "replace")
            for row in re.findall(r"<row[^>]*>(.*?)</row>", xml, re.S):
                cells = []
                for cell in re.findall(r"<c[^>]*>(.*?)</c>", row, re.S):
                    inline = re.findall(r"<is>.*?<t[^>]*>(.*?)</t>.*?</is>", cell, re.S)
                    if inline:
                        cells.append(html.unescape(inline[0]))
                        continue
                    value = re.search(r"<v[^>]*>(.*?)</v>", cell, re.S)
                    if not value:
                        continue
                    raw = value.group(1)
                    if 't="s"' in cell and raw.isdigit() and int(raw) < len(shared):
                        cells.append(shared[int(raw)])
                    else:
                        cells.append(html.unescape(raw))
                if cells:
                    rows.append("\t".join(cells))
        return "\n".join(rows) if rows else None


def _extract_epub(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        parts = []
        for name in archive.namelist():
            if name.lower().endswith((".xhtml", ".html", ".htm")):
                parts.append(_strip_xml_markup(archive.read(name).decode("utf-8", "replace")))
        text = "\n\n".join(part for part in parts if part.strip())
        return text or None


def _extract_pdf(data):
    try:  # optional dependency
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        return None
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - a broken page must not kill the request
                continue
        text = "\n\n".join(page for page in pages if page.strip())
        return text or None
    except Exception:  # noqa: BLE001 - malformed PDFs fall back to native upload
        return None


def _decode_text(data):
    for encoding in ("utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        if not text:
            return ""
        printable = sum(1 for char in text if char.isprintable() or char in "\n\r\t")
        if printable / max(1, len(text)) < 0.90:
            continue
        return text
    return None


def extract_text(filename, data, mime=None):
    '''Best-effort plain-text extraction using only the standard library.

    Returns the text, or `None` when the format needs DeepSeek's parser.
    '''
    if not data:
        return None
    mime = (mime or sniff_mime(data, filename)).lower()
    ext = _extension(filename)

    if mime == "application/pdf" or ext == "pdf":
        return _extract_pdf(data)
    if ext == "docx" or mime.endswith("wordprocessingml.document"):
        try:
            return _extract_docx(data)
        except (zipfile.BadZipFile, KeyError):
            return None
    if ext == "pptx" or mime.endswith("presentationml.presentation"):
        try:
            return _extract_pptx(data)
        except (zipfile.BadZipFile, KeyError):
            return None
    if ext == "xlsx" or mime.endswith("spreadsheetml.sheet"):
        try:
            return _extract_xlsx(data)
        except (zipfile.BadZipFile, KeyError):
            return None
    if ext == "epub" or mime == "application/epub+zip":
        try:
            return _extract_epub(data)
        except (zipfile.BadZipFile, KeyError):
            return None

    if is_image_mime(mime):
        return None

    if ext in TEXT_EXTENSIONS or mime.startswith("text/") or mime in (
        "application/json", "application/xml", "application/javascript",
        "application/x-yaml", "application/yaml",
    ):
        return _decode_text(data)

    # Unknown format: accept it only when it decodes cleanly as text.
    if len(data) <= 1024 * 1024:
        return _decode_text(data)
    return None


# --------------------------------------------------------------------------- #
# Attachment descriptors
# --------------------------------------------------------------------------- #

def _part_value(part, *keys):
    for key in keys:
        value = part.get(key)
        if isinstance(value, dict):
            value = value.get(key) or value.get("url") or value.get("file_id")
        if value:
            return value
    return None


def normalize_part(part):
    '''Turn an OpenAI/Anthropic content part into an attachment descriptor.'''
    ptype = str(part.get("type") or "").lower()

    if ptype in ("image_url", "input_image", "image"):
        url = part.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        file_id = part.get("file_id")
        entry = {
            "kind": "image",
            "name": part.get("filename") or "image",
            "mime": part.get("mime_type"),
        }
        if file_id:
            entry.update(source="file_id", file_id=str(file_id))
        elif isinstance(url, str) and url.startswith("data:"):
            entry.update(source="data_url", data_url=url)
        elif isinstance(url, str) and url:
            entry.update(source="url", url=url)
        else:
            raise AttachmentError("Image parts need 'image_url' or 'file_id'.")
        if part.get("detail"):
            entry["detail"] = part["detail"]
        return entry

    if ptype in ("file", "input_file", "document"):
        inner = part.get("file")
        if isinstance(inner, dict):
            merged = dict(part)
            merged.update({k: v for k, v in inner.items() if v})
            part = merged
        source = part.get("source") if isinstance(part.get("source"), dict) else {}

        name = part.get("filename") or part.get("name") or source.get("filename")
        file_data = part.get("file_data") or source.get("data")
        file_url = part.get("file_url") or part.get("url") or source.get("url")
        mime = part.get("mime_type") or source.get("media_type")

        entry = {"kind": "file", "name": name or "file", "mime": mime}
        if isinstance(part.get("file_id"), str):
            entry.update(source="file_id", file_id=part["file_id"])
        elif isinstance(source.get("file_id"), str):
            entry.update(source="file_id", file_id=source["file_id"])
        elif isinstance(file_data, str) and file_data:
            entry.update(source="data_url", data_url=file_data)
        elif isinstance(file_url, str) and file_url:
            entry.update(source="url", url=file_url)
        elif isinstance(part.get("file"), str) and part["file"]:
            entry.update(source="file_id", file_id=part["file"])
        else:
            raise AttachmentError(
                "File parts need 'file_id', 'file_data' or 'file_url'."
            )
        return entry

    raise AttachmentError(f"Unsupported attachment part type: {ptype or '<none>'}")


def load_attachment(entry, max_bytes=None):
    '''Resolve a descriptor into `{bytes, mime, name}`.'''
    source = entry.get("source")
    name = entry.get("name") or "upload.bin"
    mime = entry.get("mime")

    if source == "data_url":
        raw, detected = decode_data_url(entry.get("data_url"))
        mime = mime or detected
    elif source == "url":
        raw = download_url(entry.get("url"))
    elif source == "file_id":
        raise AttachmentError("File ids are resolved by the server registry.")
    elif isinstance(entry.get("bytes"), (bytes, bytearray)):
        raw = bytes(entry["bytes"])
    else:
        raise AttachmentError("Attachment has no readable content.")

    if not raw:
        raise AttachmentError(f"'{name}' is empty.")
    mime = mime or sniff_mime(raw, name)
    limit = int(max_bytes or max_bytes_for(mime, name))
    if len(raw) > limit:
        raise AttachmentError(
            f"'{name}' is {len(raw)} bytes, above the {limit} byte limit for this type."
        )
    return {"bytes": raw, "mime": mime, "name": name}


def digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Uploaded file registry
# --------------------------------------------------------------------------- #

class FileRegistry:
    '''Bounded in-memory map of OpenAI file ids to DeepSeek file ids/text.'''

    def __init__(self, max_files=256):
        self.max_files = max(1, int(max_files))
        self._files = {}
        self._order = []

    def clear(self):
        self._files.clear()
        self._order.clear()

    def create(self, name, data, mime=None, purpose="assistants",
               upstream_id=None, text=None, error=None):
        mime = mime or sniff_mime(data, name)
        file_id = upstream_id or f"file-{uuid.uuid4()}"
        record = {
            "id": file_id,
            "object": "file",
            "bytes": len(data or b""),
            "created_at": int(time.time()),
            "filename": name or "upload.bin",
            "purpose": purpose or "assistants",
            "mime": mime,
            "upstream_id": upstream_id,
            "text": text,
            "error": error,
        }
        self._files[file_id] = record
        self._order.append(file_id)
        while len(self._order) > self.max_files:
            oldest = self._order.pop(0)
            self._files.pop(oldest, None)
        return record

    def get(self, file_id):
        return self._files.get(str(file_id))

    def delete(self, file_id):
        file_id = str(file_id)
        if file_id not in self._files:
            return False
        self._files.pop(file_id, None)
        try:
            self._order.remove(file_id)
        except ValueError:
            pass
        return True

    def list(self, purpose=None):
        records = [self._files[key] for key in self._order if key in self._files]
        if purpose:
            records = [item for item in records if item.get("purpose") == purpose]
        return records


def public_file_object(record):
    '''Strip internal fields so a record can be returned as an OpenAI file.'''
    return {
        "id": record["id"],
        "object": "file",
        "bytes": record.get("bytes", 0),
        "created_at": record.get("created_at", int(time.time())),
        "filename": record.get("filename", "upload.bin"),
        "purpose": record.get("purpose", "assistants"),
    }
