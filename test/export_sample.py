"""Export the sample in a fresh Ghidra project and publish the checked XML."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


def export_sample(
    headless: Path, project_dir: Path, project_name: str, binary: Path, output: Path,
) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the final basename for Ghidra's relative .bytes references.
    with (
        TemporaryDirectory(dir=project_dir.absolute()) as project,
        TemporaryDirectory(dir=output.parent) as staging,
    ):
        xml = Path(staging) / output.name
        subprocess.run([
            headless, project, project_name, "-import", binary.absolute(),
            "-scriptPath", Path.cwd() / "ghidra_scripts",
            "-postScript", "ExportGhidraXml.java", xml,
            "-analysisTimeoutPerFile", "300", "-deleteProject",
        ], check=True)

        if not xml.is_file():
            raise SystemExit(f"Ghidra did not export {binary}")
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError as exc:
            raise SystemExit(f"Invalid Ghidra XML for {binary}: {exc}") from exc
        if root.tag != "PROGRAM":
            raise SystemExit(f"Invalid Ghidra XML for {binary}: expected <PROGRAM>")

        filenames = {
            node.attrib["FILE_NAME"] for node in root.iterfind(".//MEMORY_CONTENTS[@FILE_NAME]")
        }
        if filenames:
            # Ghidra's BytesFile strips only a trailing lowercase .xml.
            data = xml.with_name(xml.name.removesuffix(".xml") + ".bytes")
            if filenames != {data.name}:
                raise SystemExit(f"Invalid Ghidra XML for {binary}: expected references to {data.name}")
            if not data.is_file() or not data.stat().st_size:
                raise SystemExit(f"Ghidra did not export {data.name}")
            data.replace(output.parent / data.name)
        xml.replace(output)


if __name__ == "__main__":
    launcher, directory, name, sample, destination = sys.argv[1:]
    export_sample(Path(launcher), Path(directory), name, Path(sample), Path(destination))
