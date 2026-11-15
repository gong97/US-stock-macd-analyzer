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


CHINESE_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f]")

# Full-width punctuation (U+FF0C and the rest of its block). These are not
# Chinese characters, so CHINESE_RE passed them, and the ported detectors'
# notes carried 29 of them into the report before this was checked. Only the
# runtime-string test uses it: the repo-wide check cannot, because the
# valuation parsers legitimately match full-width brackets and percent signs.
FULLWIDTH_RE = re.compile(r"[\uff00-\uffef]")

# The pattern detectors were ported wholesale from the A-share project with
# their original Chinese commentary intact. That prose documents why each
# threshold is what it is, and rewriting 477 lines of it by hand would risk
# silently changing the reasoning behind numbers nobody would re-derive.
# The comments are exempt; the strings those files emit are not -- see
# test_pattern_detector_runtime_strings_are_english below.
_CJK_COMMENT_EXEMPT = ("pattern_recognition", "patterns")


def _is_cjk_exempt(path: Path) -> bool:
    parts = set(path.relative_to(ROOT).parts)
    return bool(set(_CJK_COMMENT_EXEMPT) & parts)


def test_no_chinese_text_in_source_files() -> None:
    """Everything outside the ported detectors stays ASCII."""
    for path in _source_files():
        if path.name == "test_repository_hygiene.py" or _is_cjk_exempt(path):
            continue
        text = path.read_text(encoding="utf-8")
        assert not CHINESE_RE.search(text), f"Found Chinese text in {path}"


def test_pattern_detector_runtime_strings_are_english() -> None:
    """Exempt files may keep Chinese comments, but never Chinese output.

    Anything the detectors put in a PatternResult reaches the email report, so
    executable string literals are held to the same English-only rule as the
    rest of the repo. Docstrings are excluded: they are prose, not output.
    """
    import ast

    offenders: list[str] = []

    for path in _source_files():
        if not _is_cjk_exempt(path):
            continue

        tree = ast.parse(path.read_text(encoding="utf-8"))

        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node,
                (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and (CHINESE_RE.search(node.value) or FULLWIDTH_RE.search(node.value))
            ):
                offenders.append(
                    f"{path.relative_to(ROOT)}:{node.lineno}: {node.value!r}"
                )

    assert not offenders, "Chinese in runtime strings:\n" + "\n".join(offenders)


def test_readme_documentation_contains_env_var_section() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Environment Variables" in text
    assert "SMTP_USER" in text
    assert "REPORT_EMAIL_TO" in text
    assert "/api/health" in text
