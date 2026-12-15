"""
Analyze docking results: histogram + top-hit calling (>2 SD better than mean)
"""
import sys
import csv
import statistics
import matplotlib.pyplot as plt

def main():
    results_csv = sys.argv[1]
    hits_csv_out = sys.argv[2]
    histogram_out = sys.argv[3]

    with open(results_csv) as f:
        rows = list(csv.DictReader(f))

    docked = [r for r in rows if r.get("status") == "docked" and r.get("affinity")]
    affinities = [float(r["affinity"]) for r in docked]

    mean_aff = statistics.mean(affinities)
    sd_aff = statistics.stdev(affinities)
    threshold = mean_aff - 2 * sd_aff

    print(f"Total docked: {len(docked)}")
    print(f"Mean: {mean_aff:.3f} kcal/mol")
    print(f"SD: {sd_aff:.3f} kcal/mol")
    print(f"Hit threshold (mean - 2SD): {threshold:.3f} kcal/mol")

    top_hits = [r for r in docked if float(r["affinity"]) < threshold]
    top_hits.sort(key=lambda x: float(x["affinity"]))

    print(f"Number of top hits: {len(top_hits)}")
    for r in top_hits:
        print(f"  {r['id']}: {r['affinity']} kcal/mol")

    with open(hits_csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "affinity"])
        writer.writeheader()
        for r in top_hits:
            writer.writerow({"id": r["id"], "affinity": r["affinity"]})

    plt.figure(figsize=(8, 5))
    plt.hist(affinities, bins=15, color="steelblue", edgecolor="black")
    plt.axvline(mean_aff, color="black", linestyle="-", label=f"Mean ({mean_aff:.2f})")
    plt.axvline(threshold, color="red", linestyle="--", label=f"Hit threshold ({threshold:.2f})")
    plt.xlabel("Binding Affinity (kcal/mol)")
    plt.ylabel("Number of Compounds")
    plt.title("Docking Score Distribution with Hit Threshold")
    plt.legend()
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(histogram_out, dpi=150)

if __name__ == "__main__":
    main()