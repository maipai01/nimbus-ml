"""Evaluation for criterion 9 (quantitative + qualitative).

Dataset layout (one folder per true label):
    dataset/clear/*.jpg   dataset/cloudy/*.jpg   dataset/rain_cloud/*.jpg   [dataset/night/*.jpg]

Usage:
    python bench.py dataset --runs 5 --out eval_out            # OpenCV cloud analyzer: accuracy + FPS
    python bench.py dataset --ai 10 --out eval_out             # + time/score Gemini on 10 images

Writes eval_out/report.json, eval_out/results.csv and annotated images split into
eval_out/correct/ and eval_out/wrong/ (use these as success / failure cases in the slides).
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from nimbus_ml import ai, cloud, config  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--runs", type=int, default=3, help="timing repetitions per image")
    ap.add_argument("--ai", type=int, default=0, help="also call Gemini on the first N images")
    ap.add_argument("--sky", type=float, default=config.SKY_ROI)
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--rule", action="store_true", help="evaluate the v1 HSV rule instead of the SVM")
    ap.add_argument("--ai-delay", type=float, default=3.0, help="seconds between Gemini calls (free-tier rate limit)")
    args = ap.parse_args()

    root = Path(args.dataset)
    items = [(p, d.name) for d in sorted(root.iterdir()) if d.is_dir()
             for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS]
    if not items:
        sys.exit(f"no images under {root}/<label>/")
    out = Path(args.out)
    for sub in ("correct", "wrong"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    labels = sorted({lbl for _, lbl in items} | set(cloud.LABELS))
    confusion = {t: {p: 0 for p in labels} for t in labels}
    times, rows, ai_times, ai_rows = [], [], [], []
    step = max(1, len(items) // args.ai) if args.ai else 0
    ai_pick = set(range(0, len(items), step)[: args.ai]) if args.ai else set()  # evenly spread over classes

    for i, (path, truth) in enumerate(items):
        img = cv2.imread(str(path))
        if img is None:
            print("skip unreadable", path)
            continue
        per = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            res, m = cloud.analyze(img, "", args.sky, use_svm=not args.rule)
            per.append((time.perf_counter() - t0) * 1000)
        ms = statistics.median(per)
        times.append(ms)
        pred = res["weather_label"]
        confusion[truth][pred] += 1
        ok = pred == truth
        ann = cloud.annotate(img, res, m, args.sky)
        cv2.putText(ann, f"truth={truth} pred={pred}", (10, ann.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / ("correct" if ok else "wrong") / f"{truth}__{path.stem}.jpg"), ann)
        row = {"file": str(path), "truth": truth, "pred": pred, "ok": ok, "ms": round(ms, 2), **res}
        if i in ai_pick and ai.enabled():
            # raw image + no CV hints, so the AI is judged on its own
            small = ai.shrink_jpeg(img)  # same 512 px / low-res path as production
            adv, dt = None, 0.0
            for attempt in range(3):  # transient network / quota errors
                t0 = time.perf_counter()
                adv = ai.advise(small, {}, {}, None)
                dt = (time.perf_counter() - t0) * 1000
                if adv:
                    break
                time.sleep(10 * (attempt + 1))
            time.sleep(args.ai_delay)
            if adv:
                ai_pred = "rain_cloud" if adv["rain_risk"] >= 50 else "not_rain"
                ai_ok = (ai_pred == "rain_cloud") == (truth == "rain_cloud")
                ai_times.append(dt)
                ai_rows.append({"file": str(path), "truth": truth, "ai_rain_risk": adv["rain_risk"],
                                "ai_action": adv["action"], "ai_ok": ai_ok, "ms": round(dt, 1),
                                "reason_th": adv.get("reason_th"), "model": adv.get("model"),
                                "tokens": (adv.get("tokens") or {}).get("total")})
                row.update({"ai_rain_risk": adv["rain_risk"], "ai_action": adv["action"], "ai_ms": round(dt, 1)})
                print(f"      AI risk={adv['rain_risk']:>3} -> {'OK' if ai_ok else 'BAD'} ({dt:.0f} ms)")
        rows.append(row)
        print(f"[{'OK ' if ok else 'BAD'}] {truth:>10} -> {pred:<10} {ms:6.2f} ms  {path.name}")

    n = len(rows)
    correct = sum(r["ok"] for r in rows)
    per_class = {}
    for c in labels:
        tp = confusion[c][c]
        fp = sum(confusion[t][c] for t in labels if t != c)
        fn = sum(confusion[c][p] for p in labels if p != c)
        support = sum(confusion[c].values())
        if support or tp + fp:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            per_class[c] = {"precision": round(prec, 3), "recall": round(rec, 3), "support": support}
    mean_ms = statistics.mean(times)
    report = {
        "model": rows[0]["model"] if rows else "", "images": n, "accuracy": round(correct / n, 4),
        "per_class": per_class, "confusion_matrix": confusion,
        "latency_ms": {"mean": round(mean_ms, 2), "median": round(statistics.median(times), 2),
                       "p95": round(sorted(times)[int(0.95 * (n - 1))], 2)},
        "fps": round(1000 / mean_ms, 1),
        "machine": os.environ.get("COMPUTERNAME") or os.uname().nodename,
    }
    # What the Decision Engine actually needs: "rain cloud" vs "no rain cloud"
    tp = sum(r["truth"] == "rain_cloud" and r["pred"] == "rain_cloud" for r in rows)
    fp = sum(r["truth"] != "rain_cloud" and r["pred"] == "rain_cloud" for r in rows)
    fn = sum(r["truth"] == "rain_cloud" and r["pred"] != "rain_cloud" for r in rows)
    tn = n - tp - fp - fn
    report["rain_vs_not"] = {"accuracy": round((tp + tn) / n, 4), "precision": round(tp / (tp + fp), 4) if tp + fp else 0,
                             "recall": round(tp / (tp + fn), 4) if tp + fn else 0, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    if ai_times:
        report["ai"] = {"model": config.GEMINI_MODEL, "calls": len(ai_times),
                        "rain_vs_not_accuracy": round(sum(r["ai_ok"] for r in ai_rows) / len(ai_rows), 4),
                        "svm_same_images_rain_vs_not_accuracy": round(sum(
                            (r["pred"] == "rain_cloud") == (r["truth"] == "rain_cloud")
                            for r in rows if "ai_rain_risk" in r) / len(ai_rows), 4),
                        "latency_ms_mean": round(statistics.mean(ai_times), 1),
                        "fps": round(1000 / statistics.mean(ai_times), 3),
                        "tokens_per_call_mean": round(statistics.mean(r["tokens"] or 0 for r in ai_rows), 1),
                        "results": ai_rows}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)

    print(f"\nimages={n} accuracy={report['accuracy']:.1%} mean={mean_ms:.2f} ms  FPS={report['fps']}")
    print("confusion (rows=truth, cols=pred):")
    print(" " * 12 + "".join(f"{p:>11}" for p in labels))
    for t in labels:
        print(f"{t:>12}" + "".join(f"{confusion[t][p]:>11}" for p in labels))
    print("rain vs not-rain:", report["rain_vs_not"])
    if ai_times:
        print(f"Gemini: {len(ai_times)} calls, mean {statistics.mean(ai_times):.0f} ms")
    print(f"report -> {out / 'report.json'}")


if __name__ == "__main__":
    main()
