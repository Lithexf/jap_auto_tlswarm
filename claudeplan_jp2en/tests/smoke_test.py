"""End-to-end offline test:  python tests/smoke_test.py"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import mock_ollama
from rich.console import Console
from jp2en.config import load_config
from jp2en.pipeline import run_pipeline, status
from jp2en.segment import split_sentences
from docx import Document

# --- sentence splitter unit checks
assert split_sentences("「やあ。」彼は言った。「元気？」") == ["「やあ。」", "彼は言った。", "「元気？」"], split_sentences("「やあ。」彼は言った。「元気？」")
assert split_sentences("「A」「B」") == ["「A」", "「B」"]
assert split_sentences("終わり") == ["終わり"]

mock_ollama.serve(11999)
root = Path(__file__).parent.parent
cfg = load_config(root / "config.yaml")
cfg.ollama.host = "http://127.0.0.1:11999"
cfg.ollama.retries = 1
cfg.chunking.target_chars = 80
out = Path("/tmp/jp2en_smoke"); shutil.rmtree(out, ignore_errors=True)
con = Console()
src = root / "examples" / "sample.txt"
p = run_pipeline(cfg, con, "sample", src, None, out, "all", pause=False)
assert p and p.exists(), "docx missing"
d = Document(str(p))
heads = [x.text for x in d.paragraphs if x.style.name == "Heading 1"]
print("headings:", heads)
assert len(heads) == 2 and heads[0].startswith("Chapter 1")
assert any("*   *   *" in x.text for x in d.paragraphs)
gl = (out / "glossary.yaml").read_text(encoding="utf-8")
assert "Tanaka" in gl and "Hallucination" not in gl and "田中くん" not in gl, gl   # honorific stripped, hallucination filtered
n1 = mock_ollama.CALLS["n"]
# --- resume: nothing should be re-requested
run_pipeline(cfg, con, "sample", src, None, out, "all", pause=False)
assert mock_ollama.CALLS["n"] == n1, f"resume re-ran work ({mock_ollama.CALLS['n']-n1} calls)"
status(cfg, con, out)
print((out / "review_report.md").read_text(encoding="utf-8")[:600])
print("SMOKE TEST PASSED; total mock calls:", n1)
