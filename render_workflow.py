"""Export Fig. 2 to a vector PDF with draw.io Desktop."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def find_drawio():
    candidates = (
        os.environ.get("DRAWIO_PATH"),
        shutil.which("drawio"),
        shutil.which("draw.io"),
        Path.home() / "Applications/draw.io.app/Contents/MacOS/draw.io",
        Path("/Applications/draw.io.app/Contents/MacOS/draw.io"),
    )
    return next((Path(path) for path in candidates if path and Path(path).is_file()), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drawio", type=Path, default=find_drawio())
    parser.add_argument("--diagram", type=Path, default=HERE / "figures" / "workflow.drawio")
    parser.add_argument("--out", type=Path, default=HERE / "figures" / "workflow.pdf")
    args = parser.parse_args()
    if args.drawio is None:
        parser.error("draw.io Desktop is required. Set DRAWIO_PATH or use --drawio.")
    if not args.diagram.is_file():
        parser.error(f"Diagram source does not exist: {args.diagram}")
    target = args.out.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="sag2-fig2-") as working:
        staged = Path(working) / "workflow.pdf"
        subprocess.run(
            [str(args.drawio), "--disable-update", "--export", "--timeout", "40",
             "--theme", "light", "--crop", "--width", "708", "--output", str(staged),
             str(args.diagram.resolve())],
            check=True,
        )
        if not staged.is_file() or not staged.read_bytes().startswith(b"%PDF-"):
            raise RuntimeError("draw.io did not produce a PDF.")
        shutil.copyfile(staged, target)
    print(target)


if __name__ == "__main__":
    main()
