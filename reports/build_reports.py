"""Package the editable Overleaf sources and build adjacent PDFs from each ZIP."""

import argparse
import filecmp
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

from package_overleaf import ROOT, package, report_directory


def build(lab, engine: str) -> None:
    package(lab)
    report_dir = report_directory(lab)
    with tempfile.TemporaryDirectory() as temporary:
        extracted = Path(temporary)
        with ZipFile(report_dir / "overleaf.zip") as archive:
            archive.extractall(extracted)

        if Path(engine).name.lower().startswith("tectonic"):
            environment = os.environ.copy()
            environment.setdefault("TECTONIC_CACHE_DIR", str(ROOT.parent / ".texcache"))
            subprocess.run([engine, "report.tex"], cwd=extracted, env=environment, check=True)
        else:
            command = [engine, "-interaction=nonstopmode", "-halt-on-error", "report.tex"]
            for _ in range(2):
                subprocess.run(command, cwd=extracted, check=True)

        pdf = extracted / "report.pdf"
        if not pdf.read_bytes().startswith(b"%PDF-"):
            raise RuntimeError(f"LaTeX did not produce a valid PDF for lab {lab}")
        output = report_dir / "report.pdf"
        staged = report_dir / "report.pdf.tmp"
        published = output
        try:
            shutil.copyfile(pdf, staged)
            try:
                staged.replace(output)
            except PermissionError:
                if not output.is_file() or not filecmp.cmp(staged, output, shallow=False):
                    published = report_dir / "report-updated.pdf"
                    try:
                        staged.replace(published)
                    except PermissionError:
                        if not published.is_file() or not filecmp.cmp(staged, published, shallow=False):
                            digest = hashlib.sha256(staged.read_bytes()).hexdigest()[:12]
                            published = report_dir / f"report-{digest}.pdf"
                            if not published.exists():
                                shutil.copyfile(staged, published)
                    print(f"{output} is open; current preview saved as {published}. "
                          "Close the PDF preview and rerun to restore report.pdf.")
        finally:
            staged.unlink(missing_ok=True)
        print(f"{published}: built from overleaf.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="path to tectonic or xelatex (otherwise search PATH)")
    parser.add_argument("--lab", type=int, action="append",
                        help="build only this lab; repeat for several (default: all lab directories)")
    parser.add_argument("--coursework", action="store_true", help="build the ray tracing report")
    args = parser.parse_args()
    local_tectonic = ROOT.parent / ".texlive" / "tectonic.exe"
    compiler = (args.engine or
                (str(local_tectonic) if os.name == "nt" and local_tectonic.is_file() else None) or
                shutil.which("xelatex") or shutil.which("tectonic"))
    if not compiler:
        parser.error("install Tectonic or TeX Live, or pass --engine PATH")
    # TeX Live selects the format by executable name. Keep the xelatex symlink.
    compiler = str(Path(shutil.which(compiler) or compiler).absolute())
    labs = list(args.lab or [])
    if args.coursework:
        labs.append("coursework")
    labs = labs or sorted(int(path.name[3:]) for path in ROOT.glob("lab[0-9]*")
                               if path.name[3:].isdigit() and (path / "report.tex").is_file())
    if not labs:
        parser.error("no reports/labN/report.tex files found")
    for number in labs:
        build(number, compiler)
