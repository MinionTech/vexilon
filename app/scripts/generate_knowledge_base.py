#!/usr/bin/env python3
"""
generate_knowledge_base.py
--------------------------
Dynamically generates the Chainlit Knowledge Base drawer markdown
(app/chainlit.md and app/chainlit_en-US.md) from the active document corpus,
manifest.json, and public documents.
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import urlsplit

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_knowledge_base")

_SCRIPT_DIR = Path(__file__).resolve().parent
_APP_ROOT = _SCRIPT_DIR.parent
_REPO_ROOT = _APP_ROOT.parent

PREAMBLE = """## Knowledge Base

### Data Privacy (PIPA Compliance)

This [open source](https://github.com/MinionTech/vexilon) tool is designed around the BC [Personal Information Protection Act (PIPA)](https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/03063_01).

For more information about our zero-storage model, see our [Privacy Policy](https://github.com/MinionTech/vexilon/blob/main/PRIVACY.md) and [public analytics dashboard](https://vexilon.goatcounter.com).
"""

# Ordering preferences for canonical sections
STATUTORY_ORDER = [
    "BC_Labour_Relations_Code",
    "BC_OHS_Regulation",
    "BC_Workers_Compensation_Act",
    "BC_Employment_Standards_Act",
    "BC_Human_Rights_Code",
]

POLICY_ORDER = [
    "Gov_BC_Standards_of_Conduct",
    "BC_Criminal_Notification_Procedures",
    "Gov_BC_Social_Media_Guidelines_for_Personal_Use",
    "Nexus_Test_and_Off-Duty_Conduct",
    "BCGEU_Steward_Resources",
]

FORMS_ORDER = [
    "Grievance_-_0_-_Instructions",
    "Grievance_-_A_-_Grievor_Case",
    "Grievance_-_B_-_Notify_Designates",
    "Grievance_-_C_-_Steward_Case",
    "BCGEU_Grievance_Form_Guide",
    "Policy_Grievance_Form_Guide",
]


def clean_title_from_stem(stem: str) -> str:
    """Format file stem into human-readable title."""
    return stem.replace("_-_", " - ").replace("_", " ")


def get_base_stem(stem: str) -> str:
    """Collapse multi-part stems (e.g. BC_OHS_Regulation_-_Part_01 -> BC_OHS_Regulation)."""
    if "_-_" in stem:
        prefix = stem.split("_-_")[0]
        # Only collapse if prefix matches known multi-part statutes
        if prefix in ("BC_OHS_Regulation", "BC_Workers_Compensation_Act"):
            return prefix
    return stem


def _is_pdf_url(url: str | None) -> bool:
    if not url:
        return False
    return urlsplit(url.strip()).path.lower().endswith(".pdf")


def _resolve_relative_markdown_links(text: str, source_url: str | None) -> str:
    """Resolve root-relative Markdown link targets against the upstream source origin."""
    if not source_url:
        return text
    parts = urlsplit(source_url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return text
    origin = f"{parts.scheme}://{parts.netloc}"
    return re.sub(
        r"\]\((\/(?!\/)[^)\s]+)(\s*(?:\"[^\"]*\"|'[^']*'|\([^)]*\))?\s*\))",
        rf"]({origin}\1\2",
        text,
    )


def _source_fingerprint(source: Path) -> str:
    return hashlib.sha256(source.read_bytes()).hexdigest()


def _is_generated_pdf(path: Path) -> bool:
    """True when this tool wrote the PDF. An official file is left alone."""
    import pymupdf
    try:
        with pymupdf.open(str(path)) as doc:
            return (doc.metadata or {}).get("creator") == "vexilon"
    except Exception:
        return False


def _generated_pdf_fingerprint(path: Path) -> str | None:
    import pymupdf
    try:
        with pymupdf.open(str(path)) as doc:
            subject = (doc.metadata or {}).get("subject") or ""
    except Exception:
        return None
    prefix = "sha256:"
    if subject.startswith(prefix):
        return subject[len(prefix):]
    return None


def _hosted_pdf_needs_render(source_file: Path, hosted_pdf: Path) -> bool:
    if not hosted_pdf.exists():
        return True
    if not _is_generated_pdf(hosted_pdf):
        return False
    return _generated_pdf_fingerprint(hosted_pdf) != _source_fingerprint(source_file)


def _registry_sources(data_dir: Path) -> list[dict]:
    sources_yaml_path = data_dir / "sources.yaml"
    if not sources_yaml_path.is_file():
        return []
    import yaml
    ydata = yaml.safe_load(sources_yaml_path.read_text(encoding="utf-8")) or {}
    raw_sources = ydata.get("sources")
    if raw_sources is None:
        raw_sources = []
        raw_sources.extend(ydata.get("public_sources", []))
        raw_sources.extend(ydata.get("manual_sources", []))
    return [s for s in raw_sources if isinstance(s, dict)]


def _wrap_text(font, text: str, fontsize: float, width: float) -> list[str]:
    """Wrap text on spaces so the joined lines still equal the source line."""
    if text == "":
        return [""]
    pieces: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = word if current == "" else f"{current} {word}"
        if font.text_length(candidate, fontsize) <= width:
            current = candidate
            continue
        if current:
            pieces.append(current)
        if font.text_length(word, fontsize) <= width:
            current = word
            continue
        buf = ""
        for ch in word:
            if font.text_length(buf + ch, fontsize) <= width:
                buf += ch
            else:
                if buf:
                    pieces.append(buf)
                buf = ch
        current = buf
    pieces.append(current)
    return pieces


def render_markdown_as_pdf(source: Path, dest: Path) -> None:
    """Write a PDF we host from the bot's markdown transcription.

    The upstream PDF URL can sit behind a login. People still need a file
    this app can serve. Plain lines are copied unchanged so a same-stem page
    map can find them.
    """
    import pymupdf

    serif = Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf")
    serif_bold = Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf")
    use_file = serif.is_file()
    body_font = pymupdf.Font(fontfile=str(serif)) if use_file else pymupdf.Font("helv")
    bold_font = pymupdf.Font(fontfile=str(serif_bold)) if serif_bold.is_file() else body_font
    raw = source.read_text(encoding="utf-8").replace("\uf0ac", "*")
    page_width = 612
    page_height = 792
    margin = 54
    text_width = page_width - (2 * margin)

    doc = pymupdf.open()
    page = None
    y = 0.0

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=page_width, height=page_height)
        y = float(margin)

    for line in raw.splitlines():
        stripped = line.strip()
        font = body_font
        size = 10.0
        display = stripped
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            display = stripped.lstrip("#").strip()
            font = bold_font
            size = {1: 16.0, 2: 13.0, 3: 11.0}.get(level, 10.0)
        elif stripped.startswith(">"):
            display = stripped.lstrip(">").strip().replace("**", "")
        visual = _wrap_text(font, display, size, text_width)
        leading = size + 3
        block_h = leading * max(1, len(visual))
        if page is None or (y + block_h > page_height - margin and block_h < page_height - (2 * margin)):
            new_page()
        font_kwargs = {"fontfile": str(serif if font is body_font else serif_bold)} if use_file else {"fontname": "helv"}
        if font is bold_font and serif_bold.is_file():
            font_kwargs = {"fontfile": str(serif_bold)}
        elif use_file:
            font_kwargs = {"fontfile": str(serif)}
        for piece in visual:
            page.insert_text(pymupdf.Point(margin, y + size), piece, fontsize=size, **font_kwargs)
            y += leading

    if doc.page_count == 0:
        new_page()
    doc.set_metadata({
        "title": source.stem.replace("_", " "),
        "creator": "vexilon",
        "subject": f"sha256:{_source_fingerprint(source)}",
        "creationDate": "D:20251006000000Z",
        "modDate": "D:20251006000000Z",
    })
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".tmp")
    try:
        doc.save(str(temporary), garbage=4, deflate=True, no_new_id=True)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        doc.close()
    os.replace(temporary, dest)


def resolve_document_link(
    base_stem: str,
    source_rel_path: str | None,
    public_docs_dir: Path,
    data_dir: Path,
    create_public_files: bool = True,
    pdf_url: str | None = None,
    source_url: str | None = None,
) -> str | None:
    """Resolve the best public URL for a document.

    Prefers a PDF in public/docs. When the registry names a PDF but that file
    is not one we serve, render the markdown transcription into public/docs
    and link to that copy. The upstream address may require a login.
    Otherwise falls back to markdown in public/docs.
    Returns None if no matching asset can be found.
    """
    source_file = data_dir / source_rel_path if source_rel_path else None
    hosted_pdf = public_docs_dir / f"{base_stem}.pdf"
    if (
        _is_pdf_url(pdf_url)
        and source_file is not None
        and source_file.suffix.lower() == ".md"
        and source_file.is_file()
        and create_public_files
        and _hosted_pdf_needs_render(source_file, hosted_pdf)
    ):
        render_markdown_as_pdf(source_file, hosted_pdf)
        logger.info(f"Published hosted PDF: {hosted_pdf}")

    # 1. Check for exact PDF in public/docs
    if hosted_pdf.exists():
        return f"/public/docs/{base_stem}.pdf"

    # 2. Check for PDF in forms
    forms_pdf = public_docs_dir / "forms" / f"{base_stem}.pdf"
    if forms_pdf.exists():
        return f"/public/docs/forms/{base_stem}.pdf"

    # 4. Check for MD in forms
    forms_md = public_docs_dir / "forms" / f"{base_stem}.md"
    if forms_md.exists():
        return f"/public/docs/forms/{base_stem}.md"

    # 5. Check manifest source file in data_dir and ensure public target is up-to-date
    if source_rel_path:
        source_file = data_dir / source_rel_path
        if source_file.exists():
            suffix = source_file.suffix or ".md"
            target_file = public_docs_dir / f"{base_stem}{suffix}"
            if create_public_files:
                target_file.parent.mkdir(parents=True, exist_ok=True)
                if source_file.suffix.lower() == ".md" and source_url:
                    normalized = _resolve_relative_markdown_links(
                        source_file.read_text(encoding="utf-8"),
                        source_url,
                    )
                    if not target_file.exists() or target_file.read_text(encoding="utf-8") != normalized:
                        target_file.write_text(normalized, encoding="utf-8")
                        logger.info(f"Published document: {target_file}")
                elif not target_file.exists() or target_file.stat().st_mtime < source_file.stat().st_mtime:
                    try:
                        shutil.copy2(source_file, target_file)
                        logger.info(f"Published document: {target_file}")
                    except Exception as e:
                        logger.error(f"Could not copy {source_file} to {target_file}: {e}")
                        raise
            if target_file.exists() or not create_public_files:
                return f"/public/docs/{target_file.name}"

    # 6. Check for standalone MD in public/docs
    exact_md = public_docs_dir / f"{base_stem}.md"
    if exact_md.exists():
        return f"/public/docs/{base_stem}.md"

    logger.warning(f"Could not resolve any document for stem: {base_stem}")
    return None


def _format_upstream_last_modified(raw_value: str | None) -> str:
    """Format an HTTP Last-Modified header as YYYY-MM-DD, or 'unknown' if absent."""
    raw = str(raw_value or "").strip()
    if not raw:
        return "unknown"
    try:
        parsed = email.utils.parsedate_to_datetime(raw)
        if parsed is not None:
            return parsed.date().isoformat()
    except (TypeError, ValueError):
        pass
    return raw


def _merge_freshness_dates(
    existing: tuple[str, str] | None,
    ingested: str,
    upstream_mod: str,
) -> tuple[str, str]:
    """Merge freshness dates across multi-part entries, preferring latest ISO dates."""
    if existing is None:
        return (ingested, upstream_mod)

    def _pick_latest(prev: str, curr: str) -> str:
        iso_dates = [d for d in (prev, curr) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)]
        if iso_dates:
            return max(iso_dates)
        return next((d for d in (prev, curr) if d != "unknown"), "unknown")

    prev_ingested, prev_upstream = existing
    return (_pick_latest(prev_ingested, ingested), _pick_latest(prev_upstream, upstream_mod))


def _format_kb_entry(
    title: str,
    link: str,
    stem: str,
    freshness_map: dict[str, tuple[str, str]],
) -> str:
    """Format a Knowledge Base markdown list item with ingested and upstream dates."""
    ingested, upstream_mod = freshness_map.get(stem, ("unknown", "unknown"))
    return (
        f"* [{title}]({link}) — Ingested: {ingested} | "
        f"Upstream last-modified: {upstream_mod}"
    )


def generate_knowledge_base_markdown(
    data_dir: Path | None = None,
    public_docs_dir: Path | None = None,
    create_public_files: bool = True,
    create_symlinks: bool | None = None,
) -> str:
    """Generate the full chainlit.md content based on active manifest and public documents."""
    if create_symlinks is not None:
        create_public_files = create_symlinks
    data_dir = data_dir or _APP_ROOT / "data"
    public_docs_dir = public_docs_dir or _APP_ROOT / "public" / "docs"

    manifest_path = data_dir / "manifest.json"
    sources_dict: dict[str, dict] = {}

    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            data = json.load(f)
            sources_dict = data.get("sources", {})
    else:
        # Fallback to scanning data_dir only if manifest.json does not exist
        fixtures_dir = data_dir / "test_fixtures"
        for p in data_dir.rglob("*.md"):
            if not p.is_relative_to(fixtures_dir) and not p.name.endswith(".integrity.md"):
                rel = str(p.relative_to(data_dir))
                sources_dict[rel] = {}

    # Categorize items, reading domain categories from sources.yaml when available.
    # path is the bot's markdown. A PDF url on the same entry is the human document.
    category_map: dict[str, str] = {}
    pdf_url_map: dict[str, str] = {}
    source_url_map: dict[str, str] = {}
    freshness_map: dict[str, tuple[str, str]] = {}
    try:
        for s in _registry_sources(data_dir):
            cat = s.get("category", "")
            p = s.get("path", "")
            if p and cat:
                stem = Path(p).stem
                category_map[stem] = cat.lower()
                category_map[get_base_stem(stem)] = cat.lower()
            if p:
                stem = Path(p).stem
                base_stem = get_base_stem(stem)
                ingested = str(s.get("last_synced") or "").strip() or "unknown"
                upstream_mod = _format_upstream_last_modified(s.get("upstream_last_modified"))
                freshness_map[stem] = _merge_freshness_dates(
                    freshness_map.get(stem), ingested, upstream_mod
                )
                freshness_map[base_stem] = _merge_freshness_dates(
                    freshness_map.get(base_stem), ingested, upstream_mod
                )
            url = s.get("url")
            if p and url:
                stem = Path(p).stem
                source_url_map[stem] = url
                source_url_map[get_base_stem(stem)] = url
                if _is_pdf_url(url):
                    pdf_url_map[stem] = url
                    pdf_url_map[get_base_stem(stem)] = url
    except Exception as e:
        logger.error("Failed to parse registry %s: %s", data_dir / "sources.yaml", e)
        raise

    primary_authorities: dict[str, str] = {}  # base_stem -> rel_path
    statutory_items: dict[str, str] = {}
    policy_items: dict[str, str] = {}
    form_items: dict[str, str] = {}

    for rel_path in sources_dict.keys():
        path_obj = Path(rel_path)
        stem = path_obj.stem
        base_stem = get_base_stem(stem)
        parts = path_obj.parts
        cat = category_map.get(base_stem) or category_map.get(stem)

        if cat == "agreement" or ("01_primary" in parts and "main_agreement" in stem.lower()):
            primary_authorities.setdefault(base_stem, rel_path)
        elif cat == "statutory" or "02_statutory" in parts:
            statutory_items.setdefault(base_stem, rel_path)
        elif cat == "forms" or "forms" in parts:
            form_items.setdefault(base_stem, rel_path)
        elif cat or "03_resources" in parts or "04_jurisprudence" in parts:
            policy_items.setdefault(base_stem, rel_path)

    # Also scan public_docs_dir / forms for static form PDFs
    forms_dir = public_docs_dir / "forms"
    if forms_dir.exists():
        for f in forms_dir.glob("*"):
            if f.suffix.lower() in (".pdf", ".md"):
                form_items.setdefault(f.stem, f"forms/{f.name}")

    sections = [PREAMBLE.strip()]

    # 1. Primary Authority
    sections.append("\n### Primary Authority\n")
    # Sort with preference for active Main Agreement, then other 20th Agreement documents
    sorted_primary = sorted(
        primary_authorities.keys(),
        key=lambda s: (0 if s == "BCGEU_20th_Main_Agreement" else 1 if "20th" in s else 2, s),
    )
    for stem in sorted_primary:
        link = resolve_document_link(
            stem,
            primary_authorities.get(stem),
            public_docs_dir,
            data_dir,
            create_public_files,
            pdf_url=pdf_url_map.get(stem),
            source_url=source_url_map.get(stem),
        )
        if link:
            title = clean_title_from_stem(stem)
            sections.append(_format_kb_entry(title, link, stem, freshness_map))

    # 2. Legislation & Regulations
    sections.append("\n### Legislation & Regulations\n")
    sorted_statutory = sorted(
        statutory_items.keys(),
        key=lambda s: (0, STATUTORY_ORDER.index(s)) if s in STATUTORY_ORDER else (1, s),
    )
    for stem in sorted_statutory:
        link = resolve_document_link(
            stem,
            statutory_items.get(stem),
            public_docs_dir,
            data_dir,
            create_public_files,
            pdf_url=pdf_url_map.get(stem),
            source_url=source_url_map.get(stem),
        )
        if link:
            title = clean_title_from_stem(stem)
            sections.append(_format_kb_entry(title, link, stem, freshness_map))

    # 3. Policy & Jurisprudence
    sections.append("\n### Policy & Jurisprudence\n")
    sorted_policy = sorted(
        policy_items.keys(),
        key=lambda s: (
            0 if category_map.get(s) == "conduct" else 1,
            POLICY_ORDER.index(s) if s in POLICY_ORDER else 99,
            s,
        ),
    )
    for stem in sorted_policy:
        link = resolve_document_link(
            stem,
            policy_items.get(stem),
            public_docs_dir,
            data_dir,
            create_public_files,
            pdf_url=pdf_url_map.get(stem),
            source_url=source_url_map.get(stem),
        )
        if link:
            title = clean_title_from_stem(stem)
            sections.append(_format_kb_entry(title, link, stem, freshness_map))

    # 4. Forms
    sections.append("\n### Forms\n")
    sorted_forms = sorted(
        form_items.keys(),
        key=lambda s: (0, FORMS_ORDER.index(s)) if s in FORMS_ORDER else (1, s),
    )
    for stem in sorted_forms:
        link = resolve_document_link(
            stem,
            form_items.get(stem),
            public_docs_dir,
            data_dir,
            create_public_files,
            pdf_url=pdf_url_map.get(stem),
            source_url=source_url_map.get(stem),
        )
        if link:
            title = clean_title_from_stem(stem)
            sections.append(_format_kb_entry(title, link, stem, freshness_map))

    sections.append("")
    return "\n".join(sections)


def update_knowledge_base_files(
    data_dir: Path | None = None,
    public_docs_dir: Path | None = None,
    app_root: Path | None = None,
    dry_run: bool = False,
) -> bool:
    """Generate and write chainlit.md and chainlit_en-US.md."""
    app_root = app_root or _APP_ROOT
    chainlit_md = app_root / "chainlit.md"
    chainlit_en_md = app_root / "chainlit_en-US.md"

    content = generate_knowledge_base_markdown(
        data_dir=data_dir,
        public_docs_dir=public_docs_dir,
        create_public_files=not dry_run,
    )

    if dry_run:
        existing = chainlit_md.read_text(encoding="utf-8") if chainlit_md.exists() else ""
        return existing == content

    chainlit_md.write_text(content, encoding="utf-8")

    # Handle chainlit_en-US.md symlink or regular file safely
    if os.path.islink(chainlit_en_md):
        if not chainlit_en_md.exists():
            chainlit_en_md.unlink(missing_ok=True)
            chainlit_en_md.symlink_to("chainlit.md")
    elif chainlit_en_md.exists():
        chainlit_en_md.write_text(content, encoding="utf-8")
    else:
        chainlit_en_md.symlink_to("chainlit.md")

    logger.info(f"Updated {chainlit_md}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Chainlit Knowledge Base drawer markdown.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check if chainlit.md is in sync without writing files.",
    )
    args = parser.parse_args()

    if args.check:
        in_sync = update_knowledge_base_files(dry_run=True)
        if not in_sync:
            print("ERROR: chainlit.md is out of sync with manifest/sources. Run generate_knowledge_base.py.")
            return 1
        print("OK: chainlit.md is in sync.")
        return 0

    update_knowledge_base_files(dry_run=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
