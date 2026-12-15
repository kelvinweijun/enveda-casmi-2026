"""Create a controlled RRF-offset-1 variant of the scored neural 0.25 kernel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected one {label} occurrence, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="kaggle_v19_neural025")
    parser.add_argument("--out-dir", default="kaggle_v20_neural025_rrf1")
    parser.add_argument("--kernel-id", default="varianceofx/casmi26-neural-0-25-rrf-offset-1")
    parser.add_argument("--title", default="CASMI26 Neural 0.25 RRF Offset 1")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    out_dir = Path(args.out_dir)
    code_file = "casmi26-neural025-repro.ipynb"
    notebook = json.loads((source_dir / code_file).read_text(encoding="utf-8"))

    markdown = "".join(notebook["cells"][0]["source"])
    markdown = replace_once(markdown, "CASMI26 — Corrected PubChem + fixed neural 0.25",
                            "CASMI26 — Corrected PubChem + neural 0.25, RRF offset 1",
                            "notebook heading")
    markdown = replace_once(markdown, "weight 0.25, offset 3.0",
                            "weight 0.25, offset 1.0",
                            "documented RRF setting")
    markdown = markdown.replace(
        "The reference file `submission_baseline0465.csv` preserves this run's corrected baseline.",
        "This is a one-parameter follow-up to the scored offset-3 version: only the RRF offset changes to 1.0. The reference file `submission_baseline0465.csv` preserves this run's corrected baseline.",
        1,
    )
    notebook["cells"][0]["source"] = markdown.splitlines(keepends=True)

    config = "".join(notebook["cells"][1]["source"])
    config = replace_once(config, "RRF_OFFSET = 3.0", "RRF_OFFSET = 1.0", "RRF offset")
    config = replace_once(config, "assert NEURAL_WEIGHT == 0.25 and RRF_OFFSET == 3.0",
                          "assert NEURAL_WEIGHT == 0.25 and RRF_OFFSET == 1.0",
                          "configuration assertion")
    notebook["cells"][1]["source"] = config.splitlines(keepends=True)

    apply = "".join(notebook["cells"][9]["source"])
    apply = replace_once(apply, "assert NEURAL_WEIGHT == 0.25 and RRF_OFFSET == 3.0",
                         "assert NEURAL_WEIGHT == 0.25 and RRF_OFFSET == 1.0",
                         "apply assertion")
    apply = replace_once(apply, "experiment='corrected_pubchem_fixed_neural_025'",
                         "experiment='corrected_pubchem_fixed_neural_025_rrf1'",
                         "experiment label")
    apply = replace_once(apply, "print('Fixed neural weight:',NEURAL_WEIGHT,'| Submit:",
                         "print('Fixed neural weight:',NEURAL_WEIGHT,'| RRF offset:',RRF_OFFSET,'| Submit:",
                         "run summary")
    notebook["cells"][9]["source"] = apply.splitlines(keepends=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / code_file).write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    metadata = json.loads((source_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["id"] = args.kernel_id
    metadata["title"] = args.title
    metadata["code_file"] = code_file
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(f"Wrote {out_dir / code_file}")
    print(f"Kernel: {metadata['id']} | GPU: {metadata['enable_gpu']} | Internet: {metadata['enable_internet']}")
    print("Controlled delta: neural RRF offset 3.0 -> 1.0; weight remains 0.25.")


if __name__ == "__main__":
    main()
