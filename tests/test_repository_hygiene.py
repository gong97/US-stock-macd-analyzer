import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Directories that are not our source: scanning them turns these checks into
# assertions about third-party packages (charset_normalizer ships CJK, for one).
_EXCLUDED_DIRS = {".venv", "venv", "env", "ENV", "__pycache__", ".git", "web_runs"}


def _source_files() -> list[Path]:
    """Project-owned .py files, excluding vendored and generated directories."""
    return [
        path
        for path in ROOT.rglob("*.py")
        if not _EXCLUDED_DIRS & set(path.relative_to(ROOT).parts)
    ]


def test_readme_exists() -> None:
    assert (ROOT / "README.md").exists()


def test_gitignore_exists() -> None:
    assert (ROOT / ".gitignore").exists()


def test_no_container_or_paas_deployment_files() -> None:
    """Deployment is GitHub Actions only; container/PaaS config must not creep back."""
    for name in ("Dockerfile", "render.yaml", "Procfile", "docker-compose.yml"):
        assert not (ROOT / name).exists(), f"Unexpected deployment file: {name}"


def test_mplconfigdir_set_before_matplotlib_import() -> None:
    text = (ROOT / "us_macd_analyzer.py").read_text(encoding="utf-8")
    set_index = text.find('os.environ.setdefault("MPLCONFIGDIR"')
    import_index = text.find('import matplotlib')
    assert set_index != -1, "MPLCONFIGDIR is not set before matplotlib import"
    assert import_index != -1, "matplotlib is not imported in us_macd_analyzer.py"
    assert set_index < import_index, "MPLCONFIGDIR must be set before importing matplotlib"


def test_no_akshare_imports_in_source_files() -> None:
    import_re = re.compile(r"^\s*(from|import)\s+akshare", re.IGNORECASE | re.MULTILINE)
    for path in _source_files():
        if path.name == "test_repository_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert not import_re.search(text), f"Found akshare import statement in {path}"


def test_no_chinese_text_in_source_files() -> None:
    chinese_re = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f]")
    for path in _source_files():
        if path.name == "test_repository_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert not chinese_re.search(text), f"Found Chinese text in {path}"


def test_readme_documentation_contains_env_var_section() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Environment Variables" in text
    assert "SMTP_USER" in text
    assert "REPORT_EMAIL_TO" in text
    assert "/api/health" in text
