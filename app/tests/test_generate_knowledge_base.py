import json
import pytest
from pathlib import Path
from unittest.mock import patch

from scripts.generate_knowledge_base import (
    clean_title_from_stem,
    get_base_stem,
    resolve_document_link,
    generate_knowledge_base_markdown,
    update_knowledge_base_files,
    main,
    _is_pdf_url,
    _resolve_relative_markdown_links,
)


def test_clean_title_from_stem():
    assert clean_title_from_stem("BCGEU_20th_Main_Agreement") == "BCGEU 20th Main Agreement"
    assert clean_title_from_stem("Grievance_-_0_-_Instructions") == "Grievance - 0 - Instructions"
    assert clean_title_from_stem("BC_Labour_Relations_Code") == "BC Labour Relations Code"


def test_get_base_stem():
    assert get_base_stem("BC_OHS_Regulation_-_Part_01") == "BC_OHS_Regulation"
    assert get_base_stem("BC_OHS_Regulation_-_Introduction") == "BC_OHS_Regulation"
    assert get_base_stem("BC_Workers_Compensation_Act_-_Part_08") == "BC_Workers_Compensation_Act"
    assert get_base_stem("BC_Labour_Relations_Code") == "BC_Labour_Relations_Code"
    assert get_base_stem("Grievance_-_0_-_Instructions") == "Grievance_-_0_-_Instructions"


def test_resolve_document_link_prefers_pdf(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    pdf_file = public_docs / "BC_Labour_Relations_Code.pdf"
    pdf_file.touch()

    link = resolve_document_link("BC_Labour_Relations_Code", None, public_docs, data_dir)
    assert link == "/public/docs/BC_Labour_Relations_Code.pdf"


def test_resolve_document_link_forms_pdf(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    forms_dir = public_docs / "forms"
    forms_dir.mkdir(parents=True)
    data_dir = tmp_path / "data"

    pdf_file = forms_dir / "Grievance_-_0_-_Instructions.pdf"
    pdf_file.touch()

    link = resolve_document_link("Grievance_-_0_-_Instructions", None, public_docs, data_dir)
    assert link == "/public/docs/forms/Grievance_-_0_-_Instructions.pdf"


def test_resolve_document_link_copies_file_and_preserves_suffix(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data" / "01_primary"
    data_dir.mkdir(parents=True)

    md_file = data_dir / "BCGEU_20th_Main_Agreement.md"
    md_file.write_text("# 20th Agreement", encoding="utf-8")

    link = resolve_document_link(
        "BCGEU_20th_Main_Agreement",
        "01_primary/BCGEU_20th_Main_Agreement.md",
        public_docs,
        tmp_path / "data",
        create_public_files=True,
    )
    assert link == "/public/docs/BCGEU_20th_Main_Agreement.md"
    published_target = public_docs / "BCGEU_20th_Main_Agreement.md"
    assert published_target.exists()
    assert not published_target.is_symlink()
    assert published_target.read_text(encoding="utf-8") == "# 20th Agreement"


def test_is_pdf_url_ignores_query_and_fragment():
    assert _is_pdf_url("https://example.test/agreement.pdf")
    assert _is_pdf_url("https://example.test/agreement.pdf?download=1")
    assert _is_pdf_url("https://example.test/agreement.pdf#page=5")
    assert not _is_pdf_url("https://example.test/agreement")
    assert not _is_pdf_url(None)


def test_markdown_edit_refreshes_generated_pdf(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data" / "01_primary"
    data_dir.mkdir(parents=True)
    source = data_dir / "BCGEU_20th_Main_Agreement.md"
    source.write_text("Article 1 alpha applies to regular employees.\n", encoding="utf-8")
    pdf_url = "https://www2.gov.bc.ca/assets/gov/careers/managers-supervisors/managing-employee-labour-relations/bcgeu_memorandum_settlement_draft_20th_agreement_2025.pdf"
    resolve_document_link(
        "BCGEU_20th_Main_Agreement",
        "01_primary/BCGEU_20th_Main_Agreement.md",
        public_docs,
        tmp_path / "data",
        pdf_url=pdf_url,
    )
    hosted = public_docs / "BCGEU_20th_Main_Agreement.pdf"
    first = hosted.read_bytes()

    source.write_text("Article 1 beta applies to regular employees.\n", encoding="utf-8")
    link = resolve_document_link(
        "BCGEU_20th_Main_Agreement",
        "01_primary/BCGEU_20th_Main_Agreement.md",
        public_docs,
        tmp_path / "data",
        pdf_url=pdf_url,
    )
    assert link == "/public/docs/BCGEU_20th_Main_Agreement.pdf"
    assert hosted.read_bytes() != first
    import pymupdf
    with pymupdf.open(hosted) as doc:
        text = "".join(page.get_text() for page in doc)
    assert "Article 1 beta" in text
    assert "Article 1 alpha" not in text


def test_failed_pdf_refresh_keeps_the_previous_file(tmp_path, monkeypatch):
    import pymupdf
    from scripts.generate_knowledge_base import render_markdown_as_pdf

    source = tmp_path / "agreement.md"
    source.write_text("Article 1 alpha applies to regular employees.\n", encoding="utf-8")
    dest = tmp_path / "agreement.pdf"
    render_markdown_as_pdf(source, dest)
    original = dest.read_bytes()
    source.write_text("Article 1 beta applies to regular employees.\n", encoding="utf-8")

    def fail_save(self, filename, *args, **kwargs):
        raise RuntimeError("save failed")

    monkeypatch.setattr(pymupdf.Document, "save", fail_save)
    with pytest.raises(RuntimeError, match="save failed"):
        render_markdown_as_pdf(source, dest)
    assert dest.read_bytes() == original
    assert not dest.with_name(dest.name + ".tmp").exists()


def test_resolve_document_link_hosts_pdf_instead_of_upstream_url(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data" / "01_primary"
    data_dir.mkdir(parents=True)
    (data_dir / "BCGEU_20th_Main_Agreement.md").write_text(
        "# Twentieth Main Public Service Agreement\n\nArticle 1 applies to employees.",
        encoding="utf-8",
    )

    pdf_url = "https://www2.gov.bc.ca/assets/gov/careers/managers-supervisors/managing-employee-labour-relations/bcgeu_memorandum_settlement_draft_20th_agreement_2025.pdf"
    link = resolve_document_link(
        "BCGEU_20th_Main_Agreement",
        "01_primary/BCGEU_20th_Main_Agreement.md",
        public_docs,
        tmp_path / "data",
        pdf_url=pdf_url,
    )
    assert link == "/public/docs/BCGEU_20th_Main_Agreement.pdf"
    hosted = public_docs / "BCGEU_20th_Main_Agreement.pdf"
    assert hosted.is_file()
    assert hosted.read_bytes().startswith(b"%PDF-")
    assert not (public_docs / "BCGEU_20th_Main_Agreement.md").exists()


def test_resolve_document_link_keeps_existing_hosted_pdf(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data" / "01_primary"
    data_dir.mkdir(parents=True)
    (data_dir / "BCGEU_20th_Main_Agreement.md").write_text("# 20th", encoding="utf-8")
    hosted = public_docs / "BCGEU_20th_Main_Agreement.pdf"
    hosted.write_bytes(b"%PDF-1.4 official")

    link = resolve_document_link(
        "BCGEU_20th_Main_Agreement",
        "01_primary/BCGEU_20th_Main_Agreement.md",
        public_docs,
        tmp_path / "data",
        pdf_url="https://example.test/agreement.pdf",
    )
    assert link == "/public/docs/BCGEU_20th_Main_Agreement.pdf"
    assert hosted.read_bytes() == b"%PDF-1.4 official"


def test_generate_knowledge_base_links_registry_pdf(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    primary_dir = data_dir / "01_primary"
    primary_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)
    (primary_dir / "BCGEU_20th_Main_Agreement.md").write_text("# 20th", encoding="utf-8")
    manifest = {
        "version": "1.0",
        "sources": {
            "01_primary/BCGEU_20th_Main_Agreement.md": {"hash": "abc", "size_bytes": 100}
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data_dir / "sources.yaml").write_text(
        "sources:\n"
        "- path: app/data/01_primary/BCGEU_20th_Main_Agreement.md\n"
        "  url: https://www2.gov.bc.ca/assets/gov/careers/managers-supervisors/managing-employee-labour-relations/bcgeu_memorandum_settlement_draft_20th_agreement_2025.pdf\n"
        "  type: manual\n"
        "  category: agreement\n",
        encoding="utf-8",
    )

    content = generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)
    assert "* [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)" in content
    assert "bcgeu.ca" not in content
    hosted = public_docs / "BCGEU_20th_Main_Agreement.pdf"
    assert hosted.is_file()
    assert hosted.read_bytes().startswith(b"%PDF-")


def test_resolve_document_link_refreshes_stale_markdown(tmp_path):
    import os
    import time

    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data" / "01_primary"
    data_dir.mkdir(parents=True)

    source_file = data_dir / "Test_Doc.md"
    source_file.write_text("# Initial Content", encoding="utf-8")

    published_file = public_docs / "Test_Doc.md"
    published_file.write_text("# Initial Content", encoding="utf-8")

    # Update source with newer content and explicit future mtime
    source_file.write_text("# Updated Content", encoding="utf-8")
    future_time = time.time() + 10
    os.utime(source_file, (future_time, future_time))

    link = resolve_document_link(
        "Test_Doc",
        "01_primary/Test_Doc.md",
        public_docs,
        tmp_path / "data",
        create_public_files=True,
    )
    assert link == "/public/docs/Test_Doc.md"
    assert published_file.read_text(encoding="utf-8") == "# Updated Content"


def test_resolve_document_link_returns_none_when_unresolvable(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    link = resolve_document_link("Nonexistent_Document", None, public_docs, data_dir)
    assert link is None


def test_generate_knowledge_base_markdown_structure(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    primary_dir = data_dir / "01_primary"
    primary_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)

    (primary_dir / "BCGEU_20th_Main_Agreement.md").write_text("# 20th", encoding="utf-8")

    manifest = {
        "version": "1.0",
        "sources": {
            "01_primary/BCGEU_20th_Main_Agreement.md": {"hash": "abc", "size_bytes": 100}
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    content = generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)
    assert "## Knowledge Base" in content
    assert "### Primary Authority" in content
    assert "* [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.md)" in content


def test_generate_knowledge_base_registry_conduct_ordering(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)
    (data_dir / "03_resources").mkdir(parents=True)
    (data_dir / "03_resources" / "Custom_Conduct_Doc.md").write_text("# Conduct", encoding="utf-8")
    (data_dir / "03_resources" / "Alpha_Resource_Doc.md").write_text("# Resource", encoding="utf-8")

    sources_yaml = (
        "sources:\n"
        "  - path: app/data/03_resources/Custom_Conduct_Doc.md\n"
        "    category: conduct\n"
        "  - path: app/data/03_resources/Alpha_Resource_Doc.md\n"
        "    category: resources\n"
    )
    (data_dir / "sources.yaml").write_text(sources_yaml, encoding="utf-8")

    manifest = {
        "version": "1.0",
        "sources": {
            "03_resources/Custom_Conduct_Doc.md": {"hash": "111", "size_bytes": 10},
            "03_resources/Alpha_Resource_Doc.md": {"hash": "222", "size_bytes": 10},
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    content = generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)
    conduct_pos = content.find("Custom Conduct Doc")
    alpha_pos = content.find("Alpha Resource Doc")
    assert conduct_pos != -1 and alpha_pos != -1
    assert conduct_pos < alpha_pos


def test_generate_knowledge_base_sources_yaml_corrupt_raises(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)
    manifest = {"version": "1.0", "sources": {}}
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data_dir / "sources.yaml").write_text("invalid: [yaml: string: :", encoding="utf-8")

    with pytest.raises(Exception):
        generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)


def test_generate_knowledge_base_restricts_unrecognized_markdown(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)

    # Place an arbitrary markdown file in an unrecognized subfolder without manifest/registry
    (data_dir / "99_internal").mkdir(parents=True)
    (data_dir / "99_internal" / "Secret_Notes.md").write_text("# Secret", encoding="utf-8")

    content = generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)
    assert "Secret Notes" not in content


def test_generate_knowledge_base_manifest_corrupt_raises(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)

    (data_dir / "manifest.json").write_text("{ corrupt json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)


def test_update_knowledge_base_files_dry_run(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    app_root = tmp_path / "app"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)
    app_root.mkdir(parents=True)

    manifest = {"version": "1.0", "sources": {}}
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # When file doesn't exist, dry_run returns False
    assert not update_knowledge_base_files(data_dir, public_docs, app_root, dry_run=True)

    # When file matches, dry_run returns True
    update_knowledge_base_files(data_dir, public_docs, app_root, dry_run=False)
    assert update_knowledge_base_files(data_dir, public_docs, app_root, dry_run=True)


def test_update_knowledge_base_files_broken_symlink_recovery(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    app_root = tmp_path / "app"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)
    app_root.mkdir(parents=True)

    manifest = {"version": "1.0", "sources": {}}
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Create dangling symlink
    dangling = app_root / "chainlit_en-US.md"
    dangling.symlink_to("nonexistent.md")

    update_knowledge_base_files(data_dir, public_docs, app_root, dry_run=False)
    assert dangling.exists()
    assert dangling.is_symlink()
    assert dangling.resolve() == (app_root / "chainlit.md").resolve()


def test_main_cli_check_flag(tmp_path, monkeypatch):
    app_root = tmp_path / "app"
    data_dir = app_root / "data"
    public_docs = app_root / "public" / "docs"
    data_dir.mkdir(parents=True)
    public_docs.mkdir(parents=True)

    manifest = {"version": "1.0", "sources": {}}
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    import scripts.generate_knowledge_base as gen_mod
    monkeypatch.setattr(gen_mod, "_APP_ROOT", app_root)

    # When out of sync -> returns 1
    with patch("sys.argv", ["generate_knowledge_base.py", "--check"]):
        assert main() == 1

    # Update files
    update_knowledge_base_files(data_dir, public_docs, app_root, dry_run=False)

    # When in sync -> returns 0
    with patch("sys.argv", ["generate_knowledge_base.py", "--check"]):
        assert main() == 0


def test_generate_manifest_invokes_update_knowledge_base_files(tmp_path):
    """generate_manifest invokes update_knowledge_base_files once for the corpus."""
    from scripts.generate_cache_manifest import generate_manifest

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    with patch("scripts.generate_knowledge_base.update_knowledge_base_files") as mock_update_kb:
        generate_manifest(data_dir=data_dir)
        mock_update_kb.assert_called_once_with(data_dir=data_dir)


def test_resolve_relative_markdown_links():
    text = (
        "See [Health](/gov/content/foo), [Titled](/gov/content/bar \"MyHR Guide\"), "
        "[Single](/gov/content/baz 'Guide'), [Anchor](#section), "
        "[External](https://other.example/x), [Mail](mailto:a@b.c), "
        "and [Proto](//cdn.example/x)."
    )
    resolved = _resolve_relative_markdown_links(
        text, "https://www2.gov.bc.ca/gov/content/page"
    )
    assert resolved == (
        "See [Health](https://www2.gov.bc.ca/gov/content/foo), "
        "[Titled](https://www2.gov.bc.ca/gov/content/bar \"MyHR Guide\"), "
        "[Single](https://www2.gov.bc.ca/gov/content/baz 'Guide'), [Anchor](#section), "
        "[External](https://other.example/x), [Mail](mailto:a@b.c), "
        "and [Proto](//cdn.example/x)."
    )


def test_resolve_document_link_normalizes_relative_links_in_public_copy(tmp_path):
    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    data_dir = tmp_path / "data"
    res_dir = data_dir / "03_resources"
    res_dir.mkdir(parents=True)

    original = "Read [EFAS](/gov/content/efas) or [anchor](#top).\n"
    source_file = res_dir / "BC_Test_Guide.md"
    source_file.write_text(original, encoding="utf-8")

    link = resolve_document_link(
        "BC_Test_Guide",
        "03_resources/BC_Test_Guide.md",
        public_docs,
        data_dir,
        create_public_files=True,
        source_url="https://www2.gov.bc.ca/gov/content/page",
    )
    assert link == "/public/docs/BC_Test_Guide.md"
    published = public_docs / "BC_Test_Guide.md"
    assert published.read_text(encoding="utf-8") == (
        "Read [EFAS](https://www2.gov.bc.ca/gov/content/efas) or [anchor](#top).\n"
    )
    assert source_file.read_text(encoding="utf-8") == original


def test_generate_knowledge_base_includes_freshness_dates(tmp_path):
    data_dir = tmp_path / "data"
    public_docs = tmp_path / "public" / "docs"
    (data_dir / "01_primary").mkdir(parents=True)
    (data_dir / "02_statutory").mkdir(parents=True)
    (public_docs / "forms").mkdir(parents=True)

    (data_dir / "01_primary" / "BCGEU_20th_Main_Agreement.md").write_text("# 20th", encoding="utf-8")
    (data_dir / "02_statutory" / "BC_OHS_Regulation_-_Part_01.md").write_text("# Part 1", encoding="utf-8")
    (data_dir / "02_statutory" / "BC_OHS_Regulation_-_Part_02.md").write_text("# Part 2", encoding="utf-8")
    (data_dir / "02_statutory" / "BC_OHS_Regulation_-_Part_03.md").write_text("# Part 3", encoding="utf-8")
    (public_docs / "forms" / "Grievance_-_0_-_Instructions.pdf").write_bytes(b"%PDF-1.4")

    sources_yaml = (
        "sources:\n"
        "  - path: app/data/01_primary/BCGEU_20th_Main_Agreement.md\n"
        "    category: agreement\n"
        "    last_synced: '2026-11-20'\n"
        "  - path: app/data/02_statutory/BC_OHS_Regulation_-_Part_01.md\n"
        "    category: statutory\n"
        "    last_synced: '2026-11-20'\n"
        "    upstream_last_modified: 'Fri, 20 Nov 2026 22:01:07 GMT'\n"
        "  - path: app/data/02_statutory/BC_OHS_Regulation_-_Part_02.md\n"
        "    category: statutory\n"
        "    last_synced: '2026-11-30'\n"
        "    upstream_last_modified: 'Mon, 30 Nov 2026 00:08:54 GMT'\n"
        "  - path: app/data/02_statutory/BC_OHS_Regulation_-_Part_03.md\n"
        "    category: statutory\n"
        "    last_synced: 'unparseable-date'\n"
        "    upstream_last_modified: 'unparseable-header'\n"
    )
    (data_dir / "sources.yaml").write_text(sources_yaml, encoding="utf-8")

    manifest = {
        "version": "1.0",
        "sources": {
            "01_primary/BCGEU_20th_Main_Agreement.md": {"hash": "1", "size_bytes": 10},
            "02_statutory/BC_OHS_Regulation_-_Part_01.md": {"hash": "2", "size_bytes": 10},
            "02_statutory/BC_OHS_Regulation_-_Part_02.md": {"hash": "3", "size_bytes": 10},
            "02_statutory/BC_OHS_Regulation_-_Part_03.md": {"hash": "4", "size_bytes": 10},
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    content = generate_knowledge_base_markdown(data_dir=data_dir, public_docs_dir=public_docs)
    assert (
        "* [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.md)"
        " — Ingested: 2026-11-20 | Upstream last-modified: unknown"
    ) in content
    assert (
        "* [BC OHS Regulation](/public/docs/BC_OHS_Regulation.md)"
        " — Ingested: 2026-11-30 | Upstream last-modified: 2026-11-30"
    ) in content
    assert (
        "* [Grievance - 0 - Instructions](/public/docs/forms/Grievance_-_0_-_Instructions.pdf)"
        " — Ingested: unknown | Upstream last-modified: unknown"
    ) in content

