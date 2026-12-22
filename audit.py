"""Analyze archived or locally generated contextual embedding probe results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if not denominator:
        raise ValueError("Cosine similarity is undefined for a zero vector.")
    return float(np.clip(np.dot(a,b)/denominator, -1, 1))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def compare_senses(matrix):
    a=np.asarray(matrix,dtype=float)
    if a.shape!=(6,6) or not np.allclose(a,a.T,atol=.001) or not np.allclose(np.diag(a),1,atol=.001):
        raise ValueError("Expected a symmetric six-sentence cosine matrix with a unit diagonal.")
    if np.any(~np.isfinite(a)) or np.any(np.abs(a)>1.001):
        raise ValueError("Invalid cosine values.")
    within=[a[i,j] for i in range(6) for j in range(i+1,6) if (i<3)==(j<3)]
    across=[a[i,j] for i in range(3) for j in range(3,6)]
    return {"mean_within_sense":float(np.mean(within)), "mean_across_sense":float(np.mean(across)),
            "minimum_across_sense":float(min(across)), "within_pairs":len(within),"across_pairs":len(across)}


def center_on_controls(rows):
    control=[float(r["mean"]) for r in rows if r["group"]=="control"]
    if not control:
        raise ValueError("At least one comparison control is required.")
    baseline=float(np.mean(control))
    low,high=min(control)-baseline,max(control)-baseline
    centered=[]
    for row in rows:
        value=float(row["mean"])-baseline
        verdict="above the range" if value>high+1e-12 else "below the range" if value<low-1e-12 else "inside the range"
        centered.append({**row,"recentered_score":value,"recomputed_verdict":verdict})
    return centered,baseline,low,high


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=ROOT/"records")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    args.output.mkdir(parents=True,exist_ok=True)
    raw=read_csv(args.records/"bank_similarity.csv")
    matrix=np.array([[float(row[str(i)]) for i in range(1,7)] for row in raw])
    report=compare_senses(matrix)
    fig,ax=plt.subplots(figsize=(6.5,5.5))
    im=ax.imshow(matrix,cmap="Blues",vmin=0,vmax=1)
    labels=["Finance 1","Finance 2","Finance 3","River 1","River 2","River 3"]
    ax.set_xticks(range(6),labels,rotation=45,ha="right")
    ax.set_yticks(range(6),labels)
    for i in range(6):
        for j in range(6):
            ax.text(j,i,f"{matrix[i,j]:.3f}",ha="center",va="center",
                    color="white" if matrix[i,j]>.75 else "black",fontsize=8)
    ax.set_title("Contextual similarity of the word 'bank'")
    fig.colorbar(im,ax=ax,label="Cosine similarity")
    fig.tight_layout()
    fig.savefig(args.output/"bank_similarity.png",dpi=180)
    plt.close(fig)

    distances=read_csv(args.records/"word_distances.csv")
    report["word_distances"]=distances
    controls=[]
    for stem,title in (("occupational_controls","Occupation comparison controls"),("object_controls","Object comparison controls")):
        rows=read_csv(args.records/f"{stem}.csv")
        centered,base,low,high=center_on_controls(rows)
        write_csv(args.output/f"{stem}_recentered.csv",centered)
        controls.append({"control_set":stem,"control_mean":base,"centered_range":[low,high],
                         "original_verdict_changes":[r["word"] for r in centered if r.get("verdict") and r["verdict"]!=r["recomputed_verdict"]]})
        ordered=sorted(centered,key=lambda r:r["recentered_score"])
        fig,ax=plt.subplots(figsize=(8,6))
        ax.axvspan(low,high,color="#e4e8eb",label="Control range")
        ax.barh([r["word"]+(" (control)" if r["group"]=="control" else "") for r in ordered],
                [r["recentered_score"] for r in ordered],
                color=["#345f87" if r["recomputed_verdict"]=="inside the range" else "#76334c" for r in ordered])
        ax.axvline(0,color="black",linewidth=.7)
        ax.set(title=title,xlabel="Centered cosine difference: woman minus man")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(args.output/f"{stem}.png",dpi=160)
        plt.close(fig)
    report["control_audit"]=controls
    report["source"]="Recorded coursework" if args.records.resolve()==(ROOT/"records").resolve() else "Supplied local records"
    (args.output/"audit_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    print(f"Complete. Audit saved to {args.output}",flush=True)


if __name__=="__main__":
    main()
