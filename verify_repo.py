"""Verify repository structure, required note sections, self-check counts, and links."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUBFOLDERS = ["01_Data_Mining", "02_Web_Mining"]
REQUIRED_HEADINGS = [
    "## 1. Learning Outcomes",
    "## 2. Subject Overview & The Big Picture",
    "## 3. What Is the Problem?",
    "## 4. Data Usage & Data Quality Analysis",
    "## 5. Pattern Used & Method Selection",
    "## 6. Research Trend Show",
    "## 7. Compare with Baseline",
    "## 8. Key Points, Terminology & Benchmarks",
    "## 9. Limitations & Open Challenges",
    "## 10. Quick Self-Check",
]
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def rel_or_abs_links(md: Path) -> list[tuple[str, str]]:
    text = md.read_text(encoding="utf-8")
    found = []
    for target in LINK_RE.findall(text):
        target = target.strip().split()[0].strip("<>")
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = target.split("#", 1)[0]
        if not clean:
            continue
        found.append((target, clean))
    return found


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    pdfs: list[Path] = []
    notes: list[Path] = []

    for sub in SUBFOLDERS:
        pdf_dir = ROOT / "papers" / sub
        note_dir = ROOT / "notes" / sub
        for pdf in sorted(pdf_dir.glob("*.pdf")):
            pdfs.append(pdf)
            size = pdf.stat().st_size
            if size <= 0:
                errors.append(f"Empty PDF: {pdf.relative_to(ROOT)}")
            if size > 100 * 1024 * 1024:
                errors.append(f"PDF exceeds 100 MB: {pdf.relative_to(ROOT)} ({size / 1024 / 1024:.1f} MB)")
            elif size > 50 * 1024 * 1024:
                warnings.append(f"PDF over 50 MB: {pdf.relative_to(ROOT)} ({size / 1024 / 1024:.1f} MB)")
            md = note_dir / f"{pdf.stem}.md"
            if not md.exists() or md.stat().st_size == 0:
                errors.append(f"Missing/empty note for {pdf.name}: {md.relative_to(ROOT)}")
                continue
            notes.append(md)
            text = md.read_text(encoding="utf-8")
            for heading in REQUIRED_HEADINGS:
                if heading not in text:
                    errors.append(f"Missing heading '{heading}' in {md.relative_to(ROOT)}")
            if "## 10. Quick Self-Check" in text:
                section10 = text.split("## 10. Quick Self-Check", 1)[1]
                details_count = len(re.findall(r"<details>\s*<summary>Show Answer</summary>", section10))
                if not (20 <= details_count <= 25):
                    errors.append(
                        f"Section 10 answer count {details_count} outside 20-25 in {md.relative_to(ROOT)}"
                    )
                elif details_count != 25:
                    warnings.append(
                        f"Section 10 has {details_count} answers (target 25) in {md.relative_to(ROOT)}"
                    )
            for target, clean in rel_or_abs_links(md):
                resolved = (md.parent / clean).resolve()
                if not resolved.exists():
                    errors.append(f"Broken link in {md.relative_to(ROOT)}: {target}")

    readme = ROOT / "README.md"
    if not readme.exists() or readme.stat().st_size == 0:
        errors.append("Missing/empty README.md")
    else:
        for target, clean in rel_or_abs_links(readme):
            resolved = (readme.parent / clean).resolve()
            if not resolved.exists():
                errors.append(f"Broken link in README.md: {target}")

    if len(pdfs) != 20:
        errors.append(f"Expected 20 PDFs, found {len(pdfs)}")
    if len(notes) != 20:
        errors.append(f"Expected 20 notes, found {len(notes)}")

    gitignore = ROOT / ".gitignore"
    expected_ignore = {"__pycache__/", "*.pyc", "*.tmp", ".DS_Store", ".venv/"}
    if not gitignore.exists():
        errors.append("Missing .gitignore")
    else:
        entries = {line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines() if line.strip()}
        if entries != expected_ignore:
            errors.append(f".gitignore entries differ: {sorted(entries)}")

    for sample in ["README.md", "papers/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.pdf"]:
        result = subprocess.run(
            ["git", "check-ignore", "-q", sample],
            cwd=ROOT,
            capture_output=True,
        )
        if result.returncode == 0:
            errors.append(f".gitignore unexpectedly ignores {sample}")

    print(f"PDFs checked: {len(pdfs)}")
    print(f"Notes checked: {len(notes)}")
    for p in pdfs:
        print(f"  PDF size {p.stat().st_size / 1024 / 1024:5.2f} MB  {p.relative_to(ROOT)}")
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    if errors:
        print(f"FAILED with {len(errors)} error(s)")
        return 1
    print("OK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
