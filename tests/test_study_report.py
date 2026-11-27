import csv

from app.logging.study_mode import SUMMARY_FIELDS
from app.logging.study_report import analyse, load_tlx, load_trials, main, wilcoxon_exact


def test_wilcoxon_exact_known_values():
    assert wilcoxon_exact([5, 4, 3, 2, 1, 6]) == 2 / 64  # all six one way: two-sided 1/32
    assert wilcoxon_exact([1, -1]) == 1.0
    assert wilcoxon_exact([0, 0]) is None


def test_report_from_study_csv(tmp_path):
    s, t = tmp_path / "study_summary.csv", tmp_path / "tlx.csv"
    with open(s, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for k in range(6):
            base = {x: 0 for x in SUMMARY_FIELDS}
            w.writerow({**base, "participant": f"P{k + 1:02d}", "condition": "A", "duration_s": 300 + 10 * k,
                        "final_extra": 1 if k < 3 else 0, "final_missing": 0, "final_misplaced": 1})
            w.writerow({**base, "participant": f"P{k + 1:02d}", "condition": "C", "duration_s": 200 + 5 * k})
    with open(t, "w", newline="") as f:
        f.write("participant,condition,trial,mental,physical,temporal,performance,effort,frustration,confidence\n")
        for k in range(6):
            f.write(f"P{k + 1:02d},A,1,60,30,50,40,60,50,3\nP{k + 1:02d},c,2,30,30,30,20,30,20,5\n")
    r = analyse(load_trials(s), load_tlx(t))
    assert r["conditions"]["A"]["errors"]["mean"] == 1.5 and r["conditions"]["C"]["error_free"] == 1.0
    pc = r["paired"]["A_vs_C"]
    assert pc["n"] == 6 and pc["time"]["b_better"] == 6 and abs(pc["time"]["p_exact"] - 1 / 32) < 1e-12
    assert pc["tlx"]["mean_diff"] > 0
    assert main(["--summary", str(s), "--tlx", str(t), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "results.png").stat().st_size > 10_000
