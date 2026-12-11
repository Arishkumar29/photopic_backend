"""Public Google Drive folders: list photos (in every folder inside, at any depth) and fetch them."""
import asyncio
import html
import logging
import re

from .http import client, fetch_image

log = logging.getLogger("drive")

# Photo types Drive can thumbnail. The file-type icon decides when it is there (a
# photo named without an extension still counts); the extension is the fallback.
IMAGE_EXTENSIONS = {"jpg", "jpeg", "jpe", "png", "webp", "heic", "heif", "gif", "bmp", "tif", "tiff"}
FOLDER_MIME = "application/vnd.google-apps.folder"
MAX_FOLDERS = 1000      # every level is followed; this only bounds a runaway tree
LIST_CONCURRENCY = 8    # folders read at once

_ENTRY_SPLIT = '<div class="flip-entry" id="entry-'
_HREF_RE = re.compile(r'<a href="([^"]+)"')
_TITLE_RE = re.compile(r'<div class="flip-entry-title">([^<]*)</div>')
_MIME_RE = re.compile(r'googleusercontent\.com/\d+/type/([^"?]+)')
_FOLDER_LINK_RE = re.compile(r"/drive/(?:u/\d+/)?folders/([a-zA-Z0-9_-]+)")
_RESOURCE_KEY_RE = re.compile(r"resourcekey=([a-zA-Z0-9_-]+)")


def extract_folder_id(value: str) -> str:
    """Accept a folder id or any Drive folder link (…/folders/<id>, ?id=<id>)."""
    value = (value or "").strip()
    if m := re.search(r"folders/([a-zA-Z0-9_-]+)", value):
        return m.group(1)
    if m := re.search(r"[?&]id=([a-zA-Z0-9_-]+)", value):
        return m.group(1)
    return value


def is_folder_id(value: str) -> bool:
    return bool(re.fullmatch(r"[a-zA-Z0-9_-]{10,}", value))


def thumb_url(file_id: str, width: int = 800) -> str:
    """Stable public image URL (the scraped drive-storage links are signed and expire)."""
    return f"https://lh3.googleusercontent.com/d/{file_id}=w{width}"


def photo_urls(file_id: str, width: int) -> list[str]:
    return [thumb_url(file_id, width), f"https://drive.google.com/thumbnail?id={file_id}&sz=w{width}"]


def _is_photo(name: str, mime: str | None) -> bool:
    if mime:
        return mime.startswith("image/") and "svg" not in mime
    return name.rsplit(".", 1)[-1].lower() in IMAGE_EXTENSIONS if "." in name else False


def parse_listing(page: str, folder_id: str) -> tuple[list[dict], list[tuple[str, str | None, str]]]:
    """Photos and subfolders (id, resource key, name) on one embedded folder page."""
    files, folders = [], []
    for chunk in page.split(_ENTRY_SPLIT)[1:]:
        entry_id = chunk.split('"', 1)[0]
        href = html.unescape(m.group(1)) if (m := _HREF_RE.search(chunk)) else ""
        name = html.unescape(m.group(1)).strip() if (m := _TITLE_RE.search(chunk)) else entry_id
        mime = m.group(1) if (m := _MIME_RE.search(chunk)) else None
        if (link := _FOLDER_LINK_RE.search(href)) or mime == FOLDER_MIME:
            sub = link.group(1) if link else entry_id
            if sub != folder_id:
                key = m.group(1) if (m := _RESOURCE_KEY_RE.search(href)) else None
                folders.append((sub, key, name))
        elif "/file/d/" in href and is_folder_id(entry_id) and _is_photo(name, mime):
            files.append({"id": entry_id, "name": name})
    return files, folders


async def _list(folder_id: str, resource_key: str | None = None) -> tuple[list[dict], list]:
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}"
    if resource_key:
        url += f"&resourcekey={resource_key}"
    for attempt in range(2):
        res = await client().get(url)
        if res.status_code == 200:
            return parse_listing(res.text, folder_id)
        if res.status_code not in (429, 500, 502, 503) or attempt:
            break
        await asyncio.sleep(1.5)
    raise RuntimeError(f"Google Drive returned HTTP {res.status_code} for folder {folder_id}")


async def scrape_folder(folder_id: str) -> list[dict]:
    """All photos in a public ("anyone with the link") folder and every folder inside it.

    Breadth-first, a level at a time with up to LIST_CONCURRENCY folders read at
    once. A folder reached twice (shortcuts can loop back to a parent) is read once.
    Each photo records the subfolder path it came from in `folder`.
    """
    photos: dict[str, dict] = {}
    seen = {folder_id}
    level: list[tuple[str, str | None, str]] = [(folder_id, None, "")]
    sem = asyncio.Semaphore(LIST_CONCURRENCY)
    skipped = 0

    async def read(item):
        async with sem:
            try:
                return item, await _list(item[0], item[1])
            except Exception as err:
                return item, err

    while level:
        nxt = []
        for (fid, _, path), got in await asyncio.gather(*(read(i) for i in level)):
            if isinstance(got, Exception):
                if fid == folder_id:
                    raise got
                skipped += 1
                log.warning("Skipping unreadable subfolder %s (%s): %s", fid, path, got)
                continue
            files, subfolders = got
            for f in files:
                photos.setdefault(f["id"], {**f, "folder": path, "thumbUrl": thumb_url(f["id"])})
            for sub, key, name in subfolders:
                if sub not in seen and len(seen) < MAX_FOLDERS:
                    seen.add(sub)
                    nxt.append((sub, key, f"{path} / {name}" if path else name))
        level = nxt
    if len(seen) >= MAX_FOLDERS:
        log.warning("Folder %s: stopped at %d subfolders", folder_id, MAX_FOLDERS)
    log.info("Folder %s: %d photos in %d folders (%d unreadable)", folder_id, len(photos), len(seen), skipped)
    return list(photos.values())


async def fetch_file(file_id: str, width: int = 1600) -> tuple[bytes, str]:
    for url in photo_urls(file_id, width):
        if got := await fetch_image(url, referer="https://drive.google.com/"):
            return got
    raise RuntimeError(f"Could not download Google Drive file {file_id}")
