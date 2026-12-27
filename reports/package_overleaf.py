"""Package each report as a self-contained, tested Overleaf project."""

import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
REFERENCES = (
    re.compile(r"\\input\{([^}]+)\}"),
    re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}"),
    re.compile(r"\\addplot[^;]*?\{(data/[^}]+)\}", re.DOTALL),
    re.compile(r"\\lstinputlisting(?:\[[^]]*\])?\{([^}]+)\}"),
)


def referenced_files(tex):
    for pattern in REFERENCES:
        yield from pattern.findall(tex)


def report_directory(lab):
    return ROOT / ("coursework" if lab == "coursework" else f"lab{lab}")


def package(lab):
    directory = report_directory(lab)
    archive_path = directory / "overleaf.zip"
    files = [directory / "report.tex"]
    csv_files = sorted((directory / "data").glob("*.csv"))
    if lab in (2, 3):
        csv_files = [path for path in csv_files if path.name not in {"launches.csv", "launches_by_row.csv"}]
    files.extend(csv_files)
    files.extend(sorted((directory / "data").glob("*.tex")))
    if lab == "coursework":
        # Keep the optional local profiler exports out of the submission.
        files = [p for p in files if not p.stem.startswith(("profile", "counter"))]
    files.extend(sorted((directory / "figures").glob("*.png")) if (directory / "figures").is_dir() else ())
    external = {}
    for reference in referenced_files(files[0].read_text(encoding="utf-8")):
        if (directory / reference).is_file():
            continue
        if reference.startswith("code/") and Path(reference).name == reference[5:]:
            source = ROOT.parent / Path(reference).name
            if source.is_file():
                external[reference] = source
                continue
        raise FileNotFoundError(f"{lab}: {reference}")
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(directory).as_posix())
        for reference, source in external.items():
            archive.write(source, reference)
    with tempfile.TemporaryDirectory() as location:
        with ZipFile(archive_path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt archive: {archive_path}")
            archive.extractall(location)
        extracted = Path(location)
        for reference in referenced_files((extracted / "report.tex").read_text(encoding="utf-8")):
            if not (extracted / reference).is_file():
                raise FileNotFoundError(f"Missing after extraction: {reference}")
        for reference, source in external.items():
            if (extracted / reference).read_bytes() != source.read_bytes():
                raise ValueError(f"Listing differs from checker source: {reference}")
    print(f"{archive_path}: {len(files) + len(external)} files verified")


if __name__ == "__main__":
    labs = sorted(int(path.name[3:]) for path in ROOT.glob("lab[0-9]*")
                  if path.name[3:].isdigit() and (path / "report.tex").is_file())
    for number in labs:
        package(number)
