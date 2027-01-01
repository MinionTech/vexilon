"""
tests/test_deploy_integrity.py — Automated Deployment Readiness Checks
----------------------------------------------------------------------
Verifies that the codebase is ready for a 'Green' Hugging Face Space deploy.
Ensures metadata (README), Docker safety (Containerfile), and performance 
optimizations (app.py) are correctly synchronized.
"""
import os
import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent.parent


def test_readme_metadata_sync():
    """Ensures metadata.yml has the critical metadata for Docker HF Spaces."""
    metadata_path = REPO_ROOT / "app" / "metadata.yml"
    content = metadata_path.read_text()
    
    # 1. Must be sdk: docker
    assert re.search(r"^sdk: docker", content, re.MULTILINE), \
        "README.md MUST have 'sdk: docker' for the current deployment strategy."
    
    # 2. Must have app_port: 7860 (prevents 'Still Building' status ghost)
    # Plus a warning comment to prevent drift
    assert re.search(r"^app_port: 7860.*drift", content, re.MULTILINE), \
        "README.md MUST have 'app_port: 7860' AND the sync-drift warning comment."
    
    # 3. Must NOT have Gradio-specific fields that confuse Docker mode
    assert not re.search(r"^sdk_version:", content, re.MULTILINE), \
        "README.md must NOT have 'sdk_version' — that's a Gradio SDK field, not Docker."
    assert not re.search(r"^app_file:", content, re.MULTILINE), \
        "README.md must NOT have 'app_file' — that's a Gradio SDK field, not Docker."
    
    # 4. Must have startup_duration_timeout to prevent HF from killing slow model loads
    assert re.search(r"^startup_duration_timeout: 10m", content, re.MULTILINE), \
        "README.md MUST have 'startup_duration_timeout: 10m' to prevent HF from killing the container during model loading."


def test_app_py_build_safety():
    """Ensures app.py doesn't contain global thread-pinning that hangs Docker builds."""
    app_path = REPO_ROOT / "app" / "main.py"
    content = app_path.read_text()
    
    # Check for OMP_NUM_THREADS or MKL_NUM_THREADS at top level (not inside a function)
    # This specifically checks for assignments happening outside of any def/if/with blocks
    # which is what caused our previous build-time hangs.
    
    for line in content.splitlines():
        if ("OMP_NUM_THREADS" in line or "MKL_NUM_THREADS" in line) and "=" in line:
            # If the assignment is at the start of the line (no indentation), it's global.
            # This is a basic safety check against regressions like PR #238.
            assert line.startswith(" ") or line.startswith("\t") or "os.getenv" in line or "os.environ.get" in line, \
                f"Potentially dangerous global thread pinning detected: {line.strip()}. Move this inside a function or conditioned check."


def test_containerfile_healthcheck_sync():
    """Ensures the Docker HEALTHCHECK port matches the app port."""
    containerfile_path = REPO_ROOT / "app" / "Containerfile"
    if not containerfile_path.exists():
        return # Skip if no Containerfile
        
    content = containerfile_path.read_text()
    
    # Check for the HEALTHCHECK port
    # CMD python -c "... http://localhost:7860"
    assert "localhost:7860" in content or "0.0.0.0:7860" in content, \
        "Containerfile HEALTHCHECK port must match the app port (7860)."


def test_hf_cache_security_lock():
    """Ensures hf_cache ownership has not been loosened (must remain root for security)."""
    containerfile_path = REPO_ROOT / "app" / "Containerfile"
    content = containerfile_path.read_text()
    
    # Ensure there is NO chown assigning hf_cache to the app user
    assert not re.search(r"chown\s+.*?\b(?:app|1000)\b.*?/hf_cache", content), \
        "Security Breach: hf_cache MUST NOT be owned by the app user. Revert the chown to root."


def test_compose_llm_provider_valid():
    """Ensures compose.yml uses only officially supported LLM providers."""
    compose_path = REPO_ROOT / "compose.yml"
    if not compose_path.exists():
        return
        
    content = compose_path.read_text()
    
    # Extract all lines setting AGNAV_LLM_PROVIDER at the start of a line
    # Supporting standard variables and interpolations with default values, e.g., ${AGNAV_LLM_PROVIDER:-ollama}
    providers = re.findall(r"^\s*AGNAV_LLM_PROVIDER:\s*(?:\${[A-Z0-9_]+:-)?([a-zA-Z0-9_-]+)}?", content, re.MULTILINE)
    
    supported_providers = {"ollama", "huggingface", "mock"}
    for p in providers:
        assert p.lower() in supported_providers, \
            f"Unsupported LLM provider '{p}' found in compose.yml. Supported: {supported_providers}"


def test_chainlit_markdown_links_exist():
    """Ensures all local static file links inside chainlit.md actually exist on disk."""
    chainlit_md_path = REPO_ROOT / "app" / "chainlit.md"
    if not chainlit_md_path.exists():
        return
        
    content = chainlit_md_path.read_text()
    
    # Match local links starting with /public/docs/
    # e.g., [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.md)
    local_links = re.findall(r"\]\((/public/docs/[^\)]+)\)", content)
    
    public_docs_root = REPO_ROOT / "app" / "public" / "docs"
    
    for link in local_links:
        # Strip the /public/docs/ prefix to get the relative path inside app/public/docs
        relative_path_str = link.replace("/public/docs/", "")
        
        # Resolve target physical file path
        target_file = public_docs_root / relative_path_str
        
        assert target_file.exists(), \
            f"Broken Link in chainlit.md: The asset '{link}' was linked, but '{target_file}' does not exist on disk."


def test_chainlit_markdown_matches_generated():
    """Ensures chainlit.md is in sync with the dynamically generated markdown from manifest/data."""
    import sys
    scripts_dir = REPO_ROOT / "app" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from generate_knowledge_base import generate_knowledge_base_markdown

    data_dir = REPO_ROOT / "app" / "data"
    public_docs_dir = REPO_ROOT / "app" / "public" / "docs"
    chainlit_md_path = REPO_ROOT / "app" / "chainlit.md"

    expected = generate_knowledge_base_markdown(
        data_dir=data_dir,
        public_docs_dir=public_docs_dir,
        create_public_files=False,
    )
    actual = chainlit_md_path.read_text(encoding="utf-8")

    assert actual == expected, (
        "chainlit.md is out of sync with manifest/sources. "
        "Run `python app/scripts/generate_knowledge_base.py` to regenerate."
    )


def test_manifest_source_files_exist():
    """Ensures all source files listed in data/manifest.json actually exist on disk."""
    import json
    manifest_path = REPO_ROOT / "app" / "data" / "manifest.json"
    if not manifest_path.exists():
        return
        
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception as e:
        assert False, f"manifest.json is not valid JSON: {e}"
        
    sources = manifest.get("sources", {})
    data_root = REPO_ROOT / "app" / "data"
    
    for relative_path_str in sources.keys():
        target_file = data_root / relative_path_str
        assert target_file.exists(), \
            f"Missing indexed resource: Source file '{relative_path_str}' is listed in manifest.json, but '{target_file}' does not exist on disk."


def test_primary_authority_20th_agreement_present():
    """Guards our primary collective agreement against accidental deletion or de-indexing."""
    import json
    manifest_path = REPO_ROOT / "app" / "data" / "manifest.json"
    assert manifest_path.exists(), f"Missing manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Assert present in indexed corpus
    sources = manifest.get("sources", {})
    assert "01_primary/BCGEU_20th_Main_Agreement.md" in sources, (
        "BCGEU_20th_Main_Agreement.md missing from data/manifest.json sources"
    )

    # 2. Assert source file exists and has substantive content
    source_file = REPO_ROOT / "app" / "data" / "01_primary" / "BCGEU_20th_Main_Agreement.md"
    assert source_file.is_file(), f"Source file does not exist: {source_file}"
    assert source_file.stat().st_size > 100_000, (
        f"Source file {source_file} unexpectedly small: {source_file.stat().st_size} bytes"
    )

    # 3. People open the PDF we host. The markdown stays in the bot corpus only.
    chainlit_md = (REPO_ROOT / "app" / "chainlit.md").read_text(encoding="utf-8")
    assert "* [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)" in chainlit_md, (
        "BCGEU 20th Main Agreement PDF link missing from app/chainlit.md"
    )
    hosted_pdf = REPO_ROOT / "app" / "public" / "docs" / "BCGEU_20th_Main_Agreement.pdf"
    assert hosted_pdf.is_file(), f"Hosted agreement PDF missing: {hosted_pdf}"
    assert hosted_pdf.stat().st_size > 100_000, (
        f"Hosted agreement PDF unexpectedly small: {hosted_pdf.stat().st_size} bytes"
    )
    assert hosted_pdf.read_bytes().startswith(b"%PDF-")
    published_markdown = REPO_ROOT / "app" / "public" / "docs" / "BCGEU_20th_Main_Agreement.md"
    assert not published_markdown.exists(), (
        "The 20th agreement markdown is the bot corpus, not a public download"
    )



def test_social_information_health_component_agreement_present():
    """The SIH component agreement is indexed and the drawer links the signed PDF, not a rendered copy."""
    import hashlib
    import json
    stem = "BCGEU_20th_Social_Information_Health_Component_Agreement"
    manifest = json.loads((REPO_ROOT / "app" / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert f"01_primary/{stem}.md" in manifest.get("sources", {})

    chainlit_md = (REPO_ROOT / "app" / "chainlit.md").read_text(encoding="utf-8")
    assert f"* [BCGEU 20th Social Information Health Component Agreement](/public/docs/{stem}.pdf)" in chainlit_md

    hosted_pdf = REPO_ROOT / "app" / "public" / "docs" / f"{stem}.pdf"
    assert hashlib.sha256(hosted_pdf.read_bytes()).hexdigest() == (
        "5d6854650ba808402af1a0b937f3eb2f8fa6d6f7d60cfbe345126f2469fe274b"
    ), "Hosted SIH component PDF is not the signed agreement from agreements.bcgeu.ca"


def test_side_agreements_present():
    """Each side agreement is indexed, and the drawer links the signed PDF its audit was made from."""
    import hashlib
    import json
    primary = REPO_ROOT / "app" / "data" / "01_primary"
    md_files = sorted(
        p for p in primary.glob("BCGEU_20th_[ML]OA_*.md") if not p.name.endswith(".integrity.md")
    )
    assert len(md_files) == 15
    sources = json.loads((REPO_ROOT / "app" / "data" / "manifest.json").read_text(encoding="utf-8"))["sources"]
    chainlit_md = (REPO_ROOT / "app" / "chainlit.md").read_text(encoding="utf-8")
    for md_file in md_files:
        stem = md_file.stem
        audit = primary / f"{stem}.integrity.md"
        assert audit.is_file(), f"Missing integrity audit for {stem}"
        assert f"01_primary/{stem}.md" in sources, stem
        assert f"](/public/docs/{stem}.pdf)" in chainlit_md, stem
        hosted_pdf = REPO_ROOT / "app" / "public" / "docs" / f"{stem}.pdf"
        digest = hashlib.sha256(hosted_pdf.read_bytes()).hexdigest()
        match = re.search(r"\*\*Source PDF SHA256:\*\*\s*`([0-9a-f]{64})`", audit.read_text(encoding="utf-8"))
        assert match, f"Missing Source PDF SHA256 field in {audit.name}"
        assert digest == match.group(1), f"{stem}.pdf is not the audited PDF"


def test_main_agreement_wage_scales_present():
    """The wage scales are indexed and the drawer links the excerpt of the public draft PDF."""
    import hashlib
    import json
    stem = "BCGEU_20th_Main_Agreement_Wage_Scales"
    manifest = json.loads((REPO_ROOT / "app" / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert f"01_primary/{stem}.md" in manifest.get("sources", {})

    chainlit_md = (REPO_ROOT / "app" / "chainlit.md").read_text(encoding="utf-8")
    assert f"* [BCGEU 20th Main Agreement Wage Scales](/public/docs/{stem}.pdf)" in chainlit_md

    hosted_pdf = REPO_ROOT / "app" / "public" / "docs" / f"{stem}.pdf"
    assert hashlib.sha256(hosted_pdf.read_bytes()).hexdigest() == (
        "0feeab2f6c6c3fd6af8297b3f8a9955bc91ca51aa1f447ef432bf6782a5b74dd"
    ), "Hosted wage scales PDF is not the Appendix 3 excerpt of the agreements.bcgeu.ca draft"

def test_default_model_alignment_with_spec():
    """Ensures that the default Hugging Face model in the code matches the flagship model in SPEC.md."""
    config_path = REPO_ROOT / "app" / "core" / "config.py"
    if not config_path.exists():
        config_path = REPO_ROOT / "app" / "main.py"
    spec_path = REPO_ROOT / "app" / "SPEC.md"
    
    config_content = config_path.read_text()
    spec_content = spec_path.read_text()
    
    # Extract the specified flagship model from SPEC.md (from the AGNAV_DEFAULT_MODEL row)
    spec_model_match = re.search(r'`?AGNAV_DEFAULT_MODEL`?\s*\|\s*`?([a-zA-Z0-9\-_/.]+)`?', spec_content)
    assert spec_model_match, "Could not find AGNAV_DEFAULT_MODEL definition in app/SPEC.md"
    expected_model = spec_model_match.group(1).strip()
    
    # Extract the constant value from app/core/config.py (the single source of truth)
    app_model_match = re.search(r'DEFAULT_HF_MODEL_ID\s*=\s*["\']([^"\']+)["\']', config_content)
    assert app_model_match, f"Could not find DEFAULT_HF_MODEL_ID constant in {config_path}"
    actual_model = app_model_match.group(1).strip()
    
    assert actual_model == expected_model, (
        f"Model drift detected! Codebase DEFAULT_HF_MODEL_ID is '{actual_model}' "
        f"but SPEC.md lists '{expected_model}' as the default model."
    )


def test_python_version_integrity():
    """Ensures Python runtime version does not drop below Python 3.14 in Containerfile and CI workflows."""
    # 1. Check Containerfile for base image version (must be >= 3.14)
    containerfile_path = REPO_ROOT / "app" / "Containerfile"
    if containerfile_path.exists():
        content = containerfile_path.read_text()
        match = re.search(r"FROM\s+python:([\d\.]+)", content)
        if match:
            version_str = match.group(1)
            major, minor = map(int, version_str.split(".")[:2])
            assert (major > 3) or (major == 3 and minor >= 14), \
                f"Container base image is running Python {version_str}. Downgrading below Python 3.14 is prohibited."

    # 2. Check CI workflows for python-version (must be >= 3.14)
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    if workflows_dir.exists():
        for f in workflows_dir.glob("*.yml"):
            content = f.read_text()
            matches = re.findall(r"python-version:\s*['\"]?([\d\.]+)['\"]?", content)
            for ver in matches:
                major, minor = map(int, ver.split(".")[:2])
                assert (major > 3) or (major == 3 and minor >= 14), \
                    f"CI Workflow '{f.name}' specifies python-version '{ver}'. Downgrading below Python 3.14 is prohibited."


def test_deploy_sh_strict_arguments():
    """Ensures deploy.sh fails fast when mandatory arguments are missing."""
    deploy_script = REPO_ROOT / ".github" / "scripts" / "deploy.sh"
    assert deploy_script.exists(), "deploy.sh not found"

    # 1. No arguments must fail
    res = subprocess.run([str(deploy_script)], capture_output=True, text=True)
    assert res.returncode != 0
    assert "Usage:" in res.stdout or "Usage:" in res.stderr

    # 2. Only space_name provided must fail
    res = subprocess.run([str(deploy_script), "bcgeu/navigator-test"], capture_output=True, text=True)
    assert res.returncode != 0
    assert "image_ref" in res.stderr.lower() or "image_ref" in res.stdout.lower()


def test_deploy_sh_dry_run_formatting():
    """Ensures deploy.sh dry-run constructs proper OCI image reference and Dockerfile."""
    deploy_script = REPO_ROOT / ".github" / "scripts" / "deploy.sh"

    # Tag format
    res = subprocess.run(
        [str(deploy_script), "bcgeu/navigator-test", "sha-abc1234", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "--- DRY RUN COMPLETE ---" in res.stdout
    assert "FROM ghcr.io/miniontech/vexilon/agnav:sha-abc1234" in res.stdout

    # Digest format (sha256:...)
    digest = "sha256:45b169527f87a329d479bcda8c0b29686004fa854c87ec6056535f2a72fa8b3a"
    res = subprocess.run(
        [str(deploy_script), "bcgeu/navigator-test", digest, "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "--- DRY RUN COMPLETE ---" in res.stdout
    assert f"FROM ghcr.io/miniontech/vexilon/agnav@{digest}" in res.stdout


def test_deploy_sh_lowercases_mixed_case_repository():
    """GHCR paths are lowercase, so a mixed-case GITHUB_REPOSITORY must be lowercased (#1003)."""
    deploy_script = REPO_ROOT / ".github" / "scripts" / "deploy.sh"
    env = {**os.environ, "GITHUB_REPOSITORY": "MinionTech/Vexilon"}
    res = subprocess.run(
        [str(deploy_script), "bcgeu/navigator-test", "998", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert "FROM ghcr.io/miniontech/vexilon/agnav:998" in res.stdout


# Case-modifying expansions are bash 4+ only (${v,,} ${v^^} ${v,} ${v^}, ${v~~} ${v~},
# and bash 5.1's ${v@U} ${v@L} ${v@u}; on names, positional and special parameters and
# array elements, with or without a pattern). macOS bash 3.2 fails with "bad
# substitution" (#1003), or for array elements silently skips the case change. CI runs
# bash 5, so it cannot catch them by running the scripts. Other bash 4 syntax is left
# to a real bash 3.2 check (#1007).
_BASH4_CASE_EXPANSION = re.compile(
    r"\$\{(?!!-)!?(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\$(?:[A-Za-z_][A-Za-z0-9_]*|[0-9])|\$\{(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+)\}|[@*$!?#-])(?:\[(?:[^][]|\[[^]]*\])*\]|(?<=[A-Za-z0-9_])[@*])?(?:,|\^|~|@[ULu])"
)


def _logical_lines(text):
    """Yield (first line number, line) with every backslash-newline joined.

    Bash does not join inside comments, single quotes or quoted heredocs, or after an
    escaped `\\\\`; joining there too errs strict.
    """
    start, parts = None, []
    for lineno, line in enumerate(text.splitlines(), 1):
        if start is None:
            start = lineno
        if line.endswith("\\"):
            parts.append(line[:-1])
            continue
        parts.append(line)
        yield start, "".join(parts)
        start, parts = None, []
    if parts:
        yield start, "".join(parts)


def test_case_expansion_check_covers_nested_array_index():
    # bash 3.2 runs these with the case change skipped, so only this check sees them.
    assert _BASH4_CASE_EXPANSION.search("${a[b[0]],,}")
    assert _BASH4_CASE_EXPANSION.search("${names[${order[i]}]^^}")
    assert not _BASH4_CASE_EXPANSION.search("${a[0]} [x],")


def test_case_expansion_check_covers_eval_built_indirection():
    # eval "x=\${$n,,}": bash 3.2 reports bad substitution and leaves x empty.
    assert _BASH4_CASE_EXPANSION.search('eval "x=\\${$n,,}"')
    assert _BASH4_CASE_EXPANSION.search('eval "x=\\${${n}^^}"')
    assert _BASH4_CASE_EXPANSION.search('eval "x=\\${$1,,}"')
    assert _BASH4_CASE_EXPANSION.search('eval "x=\\${${10}^^}"')
    assert not _BASH4_CASE_EXPANSION.search('eval "x=\\${$n}"')


def test_logical_lines_join_backslash_newline():
    text = 'echo "${v\\\n,,}"\necho ok\n'
    assert list(_logical_lines(text)) == [(1, 'echo "${v,,}"'), (3, "echo ok")]
    assert _BASH4_CASE_EXPANSION.search(dict(_logical_lines(text))[1])


def test_github_scripts_avoid_bash4_case_expansions():
    """.github/scripts must run under macOS bash 3.2 for local deploys (#1003)."""
    scripts = sorted((REPO_ROOT / ".github" / "scripts").glob("*.sh"))
    assert scripts, "no .github/scripts/*.sh found"
    hits = []
    for script in scripts:
        for lineno, line in _logical_lines(script.read_text()):
            # No comment skip: lines starting with # inside an unquoted heredoc or a
            # multi-line string are still expanded by bash.
            if _BASH4_CASE_EXPANSION.search(line):
                hits.append(f"{script.name}:{lineno}: {line.strip()}")
    assert not hits, "bash 4+ case-modifying expansion breaks macOS bash 3.2:\n" + "\n".join(hits)


def test_verify_deployment_sh_requires_space_id():
    """Ensures verify_deployment.sh fails fast when SPACE_ID is missing."""
    verify_script = REPO_ROOT / ".github" / "scripts" / "verify_deployment.sh"
    assert verify_script.exists(), "verify_deployment.sh not found"

    res = subprocess.run([str(verify_script)], capture_output=True, text=True)
    assert res.returncode != 0
    assert "SPACE_ID argument missing" in res.stdout or "SPACE_ID argument missing" in res.stderr


def test_verify_deployment_sh_displays_runtime_error_message(tmp_path):
    """Ensures verify_deployment.sh parses and displays runtime.errorMessage on terminal failure."""
    verify_script = REPO_ROOT / ".github" / "scripts" / "verify_deployment.sh"
    assert verify_script.exists(), "verify_deployment.sh not found"

    fake_curl = tmp_path / "curl"
    fake_curl.write_text(
        "#!/bin/sh\n"
        "cat << 'EOF'\n"
        '{"runtime": {"stage": "RUNTIME_ERROR", "errorMessage": "Fatal: ModuleNotFoundError: No module named requests"}}\n'
        "EOF\n"
        'printf "200"\n'
    )
    fake_curl.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env.get('PATH', '')}"

    res = subprocess.run(
        [str(verify_script), "test/space", "5"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode != 0
    assert "state is 'runtime_error'" in res.stdout
    assert "--- Space Error Message ---" in res.stdout
    assert "Fatal: ModuleNotFoundError: No module named requests" in res.stdout


def test_containerfile_package_copy_sync():
    """Ensures all python packages in app/ (directories with __init__.py) are explicitly copied in Containerfile."""
    containerfile_path = REPO_ROOT / "app" / "Containerfile"
    assert containerfile_path.exists(), "Containerfile not found"
    content = containerfile_path.read_text()

    app_dir = REPO_ROOT / "app"
    for item in app_dir.iterdir():
        if item.is_dir() and (item / "__init__.py").exists():
            pkg_name = item.name
            pattern = rf"COPY\s+{pkg_name}/?\s+\./{pkg_name}/?"
            assert re.search(pattern, content), (
                f"Package '{pkg_name}' has an __init__.py in app/ but is not explicitly COPY'd in app/Containerfile. "
                f"Add 'COPY {pkg_name}/ ./{pkg_name}/' to avoid runtime ModuleNotFoundError."
            )


def _pr_workflow_filters() -> dict[str, list[str]]:
    """Filter names and pathspecs from the pull request workflow."""
    content = (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text()
    filters: dict[str, list[str]] = {}
    current: str | None = None
    filters_indent: int | None = None
    for line in content.splitlines():
        if filters_indent is None:
            if line.strip() == "filters: |":
                filters_indent = len(line) - len(line.lstrip(" "))
            continue
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= filters_indent:
            break
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.endswith(":") and not stripped.startswith("-"):
            current = stripped[:-1]
            filters[current] = []
            continue
        if current and stripped.startswith("-"):
            filters[current].append(stripped[1:].strip().strip("'\""))
    return filters


def _git_pathspec_files(pathspecs: list[str]) -> set[str]:
    """Files matching the same pathspecs diff-triggers passes to git."""
    git_specs = [f":(exclude){spec[1:]}" if spec.startswith("!") else spec for spec in pathspecs]
    output = subprocess.check_output(
        ["git", "ls-files", "--", *git_specs],
        cwd=REPO_ROOT,
        text=True,
    )
    return {line for line in output.splitlines() if line}


def test_pr_workflow_selects_jobs_by_changed_files():
    """Draft status does not gate jobs, and a registry-only edit skips the test image."""
    content = (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text()
    assert "github.event.pull_request.draft" not in content
    types = re.search(r"types:\s*\[([^\]]+)\]", content)
    assert types is not None
    assert "ready_for_review" not in types.group(1)

    filters = _pr_workflow_filters()
    assert set(filters) == {"workflows", "unit", "container", "image", "analysis", "suitability", "prompts"}
    assert "app/**" in filters["unit"]
    assert "app/**" in filters["image"]
    assert filters["analysis"] == [
        "app/**",
        "tests/**",
        "compose.yml",
        ".github/**",
        "!app/data/**",
        "!app/public/**",
    ]
    assert filters["suitability"] == [
        ".github/workflows/merge.yml",
        ".github/workflows/pr.yml",
        ".github/scripts/eval_test_space.py",
        ".github/scripts/requirements-eval-test.txt",
        "app/tests/integration/suitability_prompts.json",
    ]
    assert filters["prompts"] == [
        "app/prompts/**",
        "app/services/prompts.py",
        ".github/scripts/eval_pr_prompts.sh",
    ]
    assert "!app/data/sources.yaml" in filters["container"]
    assert ".github/workflows/**" not in filters["container"]

    container_files = _git_pathspec_files(filters["container"])
    unit_files = _git_pathspec_files(filters["unit"])
    image_files = _git_pathspec_files(filters["image"])
    suitability_files = _git_pathspec_files(filters["suitability"])
    assert "app/data/sources.yaml" not in container_files
    assert "app/indexing.py" in container_files
    assert "app/data/sources.yaml" in unit_files
    assert "app/data/sources.yaml" in image_files
    # A skipped build would skip the prompt check, and PR Results reads a skip as a pass.
    prompt_files = _git_pathspec_files(filters["prompts"])
    assert prompt_files and prompt_files <= image_files
    assert ".github/workflows/merge.yml" in suitability_files
    assert "app/data/sources.yaml" not in suitability_files


def test_prod_smoke_prompts_and_merge_job():
    """PROD post-deploy smoke suite passes eval_test_space schema validation and is wired in merge.yml."""
    import json
    import sys

    sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
    import eval_test_space

    prompts_path = REPO_ROOT / "app" / "tests" / "integration" / "prod_smoke_prompts.json"
    data = json.loads(prompts_path.read_text())
    prompts = data.get("prompts", [])
    types = {p.get("expected_type") for p in prompts}
    assert {"positive", "abstention"} <= types

    corpus = eval_test_space.load_corpus_metadata(REPO_ROOT / "app" / "data")
    errors = eval_test_space.validate_prompt_suite(data, corpus=corpus)
    assert errors == [], f"Smoke suite schema errors: {errors}"

    merge_yml = (REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text()
    assert "smoke-prod:" in merge_yml
    assert "needs: [deploy-prod]" in merge_yml
    assert "--space-id bcgeu/navigator" in merge_yml
    assert "--prompts app/tests/integration/prod_smoke_prompts.json" in merge_yml


def test_pr_workflow_builds_the_image_once():
    """Test jobs wait for the one build, and still run when only compose.yml changed and it is skipped."""
    jobs = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text())["jobs"]
    assert jobs["build"]["needs"] == "check"
    assert jobs["build"]["if"] == "needs.check.outputs.image == 'true'"
    bakes = {name for name, job in jobs.items() if any("bake-action" in step.get("uses", "") for step in job.get("steps", []))}
    assert bakes == {"validate-cache", "test-integration-model", "test-integration-app", "test-ui-e2e"}
    for name in bakes:
        assert "build" in jobs[name]["needs"], name
        assert "!cancelled() && needs.check.outputs.container == 'true'" in jobs[name]["if"], name
        assert """contains(fromJSON('["success", "skipped"]'), needs.build.result)""" in jobs[name]["if"], name
        bake = next(step for step in jobs[name]["steps"] if "bake-action" in step.get("uses", ""))
        assert "*.args.PREVIOUS_IMAGE=${{ needs.build.outputs.image ||" in bake["with"]["set"], name


def test_pr_workflow_propagates_compose_test_exit_codes():
    """Every docker compose test job in pr.yml must propagate the test container exit code."""
    content = (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text()
    compose_lines = [
        stripped
        for line in content.splitlines()
        if "docker compose up" in (stripped := line.strip()) and not stripped.startswith("#")
    ]
    assert len(compose_lines) == 4, f"Expected 4 docker compose up commands, got: {compose_lines}"
    for line in compose_lines:
        match = re.search(
            r"docker compose up\s+--abort-on-container-exit\s+--exit-code-from\s+(?P<svc>[\w-]+)\s+(?P=svc)\s*$",
            line,
        )
        assert match, f"Missing --abort-on-container-exit --exit-code-from <service>: {line}"


