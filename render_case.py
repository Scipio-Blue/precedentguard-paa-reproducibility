"""Print the Fig. 1 HTML to vector PDF with Chromium."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def find_chromium():
    candidates = (
        os.environ.get("CHROME_PATH"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("google-chrome"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    return next((Path(path) for path in candidates if path and Path(path).is_file()), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", type=Path, default=find_chromium())
    parser.add_argument("--out", type=Path, default=HERE / "figures" / "case.pdf")
    args = parser.parse_args()
    if args.chrome is None:
        parser.error("Chromium is required. Set CHROME_PATH or use --chrome.")
    target = args.out.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="sag2-fig1-") as working:
        stage = Path(working)
        pdf = stage / "case.pdf"
        subprocess.run(
            [str(args.chrome), "--headless", "--disable-gpu", "--no-first-run",
             "--no-pdf-header-footer", f"--user-data-dir={stage / 'profile'}",
             f"--print-to-pdf={pdf}", (HERE / "figures" / "case.html").as_uri()],
            check=True, capture_output=True, text=True,
        )
        if not pdf.is_file() or not pdf.read_bytes().startswith(b"%PDF-"):
            raise RuntimeError("Chromium did not produce a PDF.")
        shutil.copyfile(pdf, target)
    print(target)


if __name__ == "__main__":
    main()
