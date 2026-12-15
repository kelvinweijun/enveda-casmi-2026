"""Build a graph-reranked variant of the scored offset-1 submission notebook."""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected one {label} occurrence, found {count}")
    return text.replace(old, new, 1)


def graph_submission_module() -> str:
    return r'''"""RRF fusion for the frozen baseline, existing neural channel, and graph ensemble."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def _rank(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite candidate ranking values")
    order=np.argsort(-values,kind="stable")
    ranks=np.empty(len(values),dtype=np.int64)
    ranks[order]=np.arange(1,len(values)+1)
    return ranks

def apply(neural_evidence,graph_evidence,baseline,output,weight=0.25,graph_weight=0.10,offset=1.0):
    f=pd.read_parquet(neural_evidence)
    graph=pd.read_parquet(graph_evidence)
    base=pd.read_csv(baseline,dtype=str,keep_default_na=False)
    join=["molecule_id","smiles","baseline_rank"]
    assert not graph.duplicated(join).any(),"Graph evidence has duplicate candidate rows"
    f=f.merge(graph[join+["graph_rank","graph_ok"]],on=join,how="left",validate="one_to_one",sort=False)
    f["graph_ok"]=f.graph_ok.fillna(False).astype(bool)
    groups={str(mid):g for mid,g in f.groupby("molecule_id",sort=False)}
    rows=[];audit=[]
    assert base.molecule_id.is_unique and set(groups)==set(base.molecule_id.astype(str))
    for mid,text in base.itertuples(index=False):
        mid=str(mid);g=groups[mid].sort_values("baseline_rank",kind="stable")
        original=text.split(";")
        assert g.smiles.tolist()==original,mid
        neural_active=bool(g.processed.iloc[0]) and bool(g.neural_ok.all())
        graph_active=bool(neural_active and bool(g.graph_ok.all()) and bool(g.graph_rank.notna().all()))
        if neural_active:
            base_rank=g.baseline_rank.to_numpy(dtype=float)
            neural_rank=_rank(g.neural_score.to_numpy(dtype=float))
            score=1.0/(offset+base_rank)+weight/(offset+neural_rank)
            if graph_active:
                graph_rank=g.graph_rank.to_numpy(dtype=float)
                score=score+graph_weight/(offset+graph_rank)
            order=np.argsort(-score,kind="stable")
        else:
            order=np.arange(len(g))
        new=g.smiles.iloc[order].tolist()
        assert len(new)==len(original) and set(new)==set(original),mid
        assert len(new)<=25 and len(set(new))==len(new)
        rows.append((mid,";".join(new)))
        audit.append(dict(molecule_id=mid,processed=neural_active,graph_active=graph_active,
            changed=new!=original,changed_top1=new[0]!=original[0],candidate_count=len(new),
        neural_weight=float(weight),graph_weight=float(graph_weight),rrf_offset=float(offset)))
    result=pd.DataFrame(rows,columns=["molecule_id","smiles"])
    assert result.molecule_id.tolist()==base.molecule_id.astype(str).tolist()
    result.to_csv(output,index=False)
    out=Path(output).parent
    pd.DataFrame(audit).to_csv(out/"graph_rerank_audit.csv",index=False)
    report=dict(method="baseline + neural + three-seed graph rank reciprocal-rank fusion",
        neural_weight=weight,graph_weight=graph_weight,rrf_offset=offset,
        weights_validated=False,validation_scope="Fixed submission experiment; no hidden-label access",
        candidate_set_preserved=True,graph_active_rows=int(sum(bool(x["graph_active"]) for x in audit)),
        changed_rows=int(sum(bool(x["changed"]) for x in audit)),
        changed_top1=int(sum(bool(x["changed_top1"]) for x in audit)),
        rows=int(len(rows)),frozen_sha256=hashlib.sha256(Path(baseline).read_bytes()).hexdigest(),
        experimental_sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest())
    (out/"graph_submission_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2));return report
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", default="kaggle_v20_neural025_rrf1")
    ap.add_argument("--out-dir", default="kaggle_v21_graphnet_rerank")
    ap.add_argument("--kernel-id", default="varianceofx/casmi26-neural025-graphnet-rerank")
    ap.add_argument("--title", default="CASMI26 Neural025 Graphnet Rerank")
    ap.add_argument("--max-train-spectra", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seeds", default="2026,2027,3041")
    ap.add_argument("--neural-weight", type=float, default=0.25)
    ap.add_argument("--graph-weight", type=float, default=0.10)
    ap.add_argument("--offset", type=float, default=1.0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    source_dir, out_dir = Path(args.source_dir), Path(args.out_dir)
    code_file = "casmi26-neural025-graphnet-rerank.ipynb"
    notebook = json.loads((source_dir / "casmi26-neural025-repro.ipynb").read_text(encoding="utf-8"))

    # Bundle only source/configuration. The graph model is trained from the live
    # competition train.parquet inside the varianceofx submission run.
    package = root / "casmi"
    trainer = root / "scripts" / "19_graphnet_candidate_scores.py"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(package.glob("*.py")):
            zf.write(path, arcname=f"graphnet_source/casmi/{path.name}")
        zf.write(root / "configs" / "default.yaml", arcname="graphnet_source/configs/default.yaml")
        zf.write(trainer, arcname="graphnet_source/scripts/19_graphnet_candidate_scores.py")
    bundle_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    cell0 = "".join(notebook["cells"][0]["source"])
    cell0 = cell0.replace("Submission-only experiment.",
        "Submission-only experiment. Adds a three-seed direct spectrum-to-graph score after the frozen baseline and existing neural score.", 1)
    cell0 = cell0.replace("weight 0.25, offset 1.0", "neural weight 0.25, graph weight 0.10, offset 1.0", 1)
    cell0 = cell0.replace("Runtime\nOne baseline inference run and one neural scoring run.",
        "Runtime\nOne baseline inference run, one neural scoring run, and three graph-ranker training passes on 100,000 randomly sampled training spectra each.", 1)
    notebook["cells"][0]["source"] = cell0.splitlines(keepends=True)

    config = f"NEURAL_WEIGHT = {args.neural_weight}\nGRAPH_WEIGHT = {args.graph_weight}\nRRF_OFFSET = {args.offset}\nassert NEURAL_WEIGHT == 0.25 and GRAPH_WEIGHT >= 0 and RRF_OFFSET == 1.0\n"
    notebook["cells"][1]["source"] = config.splitlines(keepends=True)

    setup = "".join(notebook["cells"][3]["source"])
    setup = replace_once(setup,
        "import os,sys,json,base64,hashlib,subprocess,shutil",
        "import os,sys,json,base64,hashlib,subprocess,shutil,io,zipfile",
        "setup imports")
    setup = replace_once(setup, "FROZEN_SHA256=", f"GRAPH_BUNDLE_B64={bundle_b64!r}\nFROZEN_SHA256=",
                         "graph source bundle")
    setup = replace_once(setup,
        "for name,text in MODULES.items():(CODE/name).write_text(text)",
        "for name,text in MODULES.items():(CODE/name).write_text(text)\n"
        f"MODULES['graph_submission.py']={graph_submission_module()!r}\n"
        "(CODE/'graph_submission.py').write_text(MODULES['graph_submission.py'])\n"
        "GRAPH_ROOT=ROOT/'graphnet_source'\n"
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(GRAPH_BUNDLE_B64))) as zf: zf.extractall(ROOT)\n",
        "module materialization")
    notebook["cells"][3]["source"] = setup.splitlines(keepends=True)

    graph_cell = f'''graph_cmd=[sys.executable,GRAPH_ROOT/'scripts'/'19_graphnet_candidate_scores.py',
    '--source-root',GRAPH_ROOT,'--train',COMP/'train.parquet',
    '--evidence',ROOT/'frozen_candidate_evidence.parquet',
    '--queries',ROOT/'effective_query_spectra.parquet',
    '--out',ROOT/'graph_candidate_scores.parquet',
    '--max-train-spectra','{args.max_train_spectra}','--epochs','{args.epochs}',
    '--seeds','{args.seeds}','--threads','4']
try:
    run_logged(graph_cmd,ROOT/'submission_graph.log')
except Exception as exc:
    # Preserve the scored offset-1 pipeline if the optional graph stage fails.
    print('Graph stage failed; use the baseline + neural result:',repr(exc),flush=True)
    import pandas as pd
    fallback=pd.read_parquet(ROOT/'frozen_candidate_evidence.parquet')
    fallback['graph_rank']=fallback['baseline_rank'].astype(int)
    fallback['graph_ok']=False
    fallback.to_parquet(ROOT/'graph_candidate_scores.parquet',index=False)
'''
    graph_cell = {"cell_type": "code", "execution_count": None, "id": "train-and-score-graphnet",
                  "metadata": {}, "outputs": [], "source": graph_cell.splitlines(keepends=True)}
    notebook["cells"].insert(8, graph_cell)
    markdown = "".join(notebook["cells"][9]["source"])
    markdown = markdown.replace("Apply fixed 0.25 fusion", "Apply fixed neural and graph rank fusion", 1)
    notebook["cells"][9]["source"] = markdown.splitlines(keepends=True)

    apply_cell = "".join(notebook["cells"][10]["source"])
    apply_cell = replace_once(apply_cell, "from submission import apply", "from graph_submission import apply",
                              "graph fusion import")
    apply_cell = replace_once(apply_cell,
        "REPORT=apply(ROOT/'neural_candidate_features.parquet',ROOT/'submission_baseline0465.csv',\n    ROOT/'submission.csv',weight=NEURAL_WEIGHT,offset=RRF_OFFSET)",
        "REPORT=apply(ROOT/'neural_candidate_features.parquet',ROOT/'graph_candidate_scores.parquet',\n    ROOT/'submission_baseline0465.csv',ROOT/'submission.csv',weight=NEURAL_WEIGHT,\n    graph_weight=GRAPH_WEIGHT,offset=RRF_OFFSET)",
        "graph-aware submission application")
    apply_cell = replace_once(apply_cell, "experiment='corrected_pubchem_fixed_neural_025_rrf1',",
                              "experiment='corrected_pubchem_neural_graph_rrf1',\n    graph_seeds='" + args.seeds + "',", "experiment label")
    apply_cell = replace_once(apply_cell, "print('Fixed neural weight:',NEURAL_WEIGHT,'| RRF offset:',RRF_OFFSET,'| Submit:",
        "print('Fixed weights: neural',NEURAL_WEIGHT,'graph',GRAPH_WEIGHT,'| RRF offset:',RRF_OFFSET,'| Submit:",
        "run summary")
    apply_cell = replace_once(apply_cell,
        "for name in ['submission.csv','submission_baseline0465.csv','neural_submission_report.json',",
        "for name in ['submission.csv','submission_baseline0465.csv','graph_candidate_scores.parquet',\n             'graph_submission_report.json','graph_rerank_audit.csv','neural_submission_report.json',",
        "output links")
    notebook["cells"][10]["source"] = apply_cell.splitlines(keepends=True)

    # These cells are no longer valid after the controlled graph-rerank modification.
    notebook["cells"][0]["metadata"] = {}
    notebook["cells"][0]["id"] = "graph-rerank-overview"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / code_file).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    metadata = json.loads((source_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["id"] = args.kernel_id
    metadata["title"] = args.title
    metadata["code_file"] = code_file
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / code_file}")
    print(f"Kernel: {metadata['id']} | GPU: {metadata['enable_gpu']} | Internet: {metadata['enable_internet']}")
    print(f"Embedded graph source bundle: {len(buf.getvalue()):,} bytes")
    print(f"Fixed graph RRF weight: {args.graph_weight}; seeds: {args.seeds}")


if __name__ == "__main__":
    main()
