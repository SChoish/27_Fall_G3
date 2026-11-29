"""Audit and report the held-out source-domain checkpoint comparisons."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.collect_tx_deltas import SOURCE_DOMAINS, export_measurements
from experiments.run_serdes_seven import d, read
from experiments.train_tx_deltas import MODES


def report(campaigns, destination):
    source = campaigns / "serdes_pdk_source"
    dataset_path = source / "dataset.json"
    dataset = read(dataset_path)
    if dataset["physical_source_measurements"] != dict.fromkeys(SOURCE_DOMAINS, 288):
        raise ValueError("Wrong source measurement budget")
    with TemporaryDirectory() as scratch:
        replay = Path(scratch)
        export_measurements(source, replay, SOURCE_DOMAINS)
        if read(replay / "dataset.json") != dataset:
            raise ValueError("Source pairs differ from the physical measurement files")

    rows = {}
    pooled = {mode: dict(false_pass=0, failed_examples=0, top_picks_passed=0, ranked_groups=0) for mode in MODES}
    for held in SOURCE_DOMAINS:
        folder = campaigns / f"serdes_loo_{held}"
        settings, fits = [read(folder / name) for name in ("protocol.json", "summary.json")]
        if (set(settings["train_domains"]) != set(SOURCE_DOMAINS) - {held}
                or settings["validation_domains"] != [held] or settings["data_sha256"] != d.file_hash(dataset_path)):
            raise ValueError(f"Source split mismatch for {held}")
        rows[held] = {}
        for mode in MODES:
            subdir = folder / mode
            fit = read(subdir / "complete.json")
            if fits[mode] != fit:
                raise ValueError(f"Completed model and summary differ for {held}/{mode}")
            for name, digest in fit["files"].items():
                if d.file_hash(subdir / name) != digest:
                    raise ValueError(f"Completed model file changed: {subdir / name}")
            metrics = read(subdir / "validation.json")
            if [r["epoch"] for r in metrics] != list(range(10, 101, 10)):
                raise ValueError("Missing source validation checkpoint")
            best = min(metrics, key=lambda r: (r["false_pass_rate"], r["mse"]))
            rows[held][mode] = best
            for key in ("false_pass", "failed_examples", "ranked_groups"):
                pooled[mode][key] += best[key]
            pooled[mode]["top_picks_passed"] += round(best["top_pick_pass_rate"] * best["ranked_groups"])

    lines = [
        "# 도메인 단위 소스 보류 검증", "",
        "네 도메인에서 소스 SPICE 1,152회를 수행해 조건별 변화량 1,024개를 얻었다. "
        "각 행의 도메인은 학습에서 제외했고, 그 도메인의 거짓 합격 비율과 변화량 MSE 순으로 "
        "100 epoch 중 체크포인트를 고르는 데 사용했다. 소스 보류 검증 결과이며, 별도로 동결한 "
        "GF180 전단 분리 실측 성적과 함께 해석한다.", "",
        "| 보류 도메인 | 모델 | 선택 epoch | 거짓 합격 / 실제 실패 | 표준화 변화량 MSE | "
        "마진 악화 MAE (V/VDD) | 고른 후보 실제 합격 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for domain, scores in rows.items():
        for mode, r in scores.items():
            mae = r["margin_drop_mae_vvdd"]
            passed = round(r["top_pick_pass_rate"] * r["ranked_groups"])
            lines.append(f"| {domain} | {mode} | {r['epoch']} | {r['false_pass']}/{r['failed_examples']} | "
                         f"{r['mse']:.4f} | {'—' if mae is None else f'{mae:.5f}'} | "
                         f"{passed}/{r['ranked_groups']} |")
    lines += ["", "| 모델 | 거짓 합격 / 실제 실패 | 고른 후보 실제 합격 |", "|---|---:|---:|"]
    for mode, score in pooled.items():
        lines.append(f"| {mode} | {score['false_pass']}/{score['failed_examples']} | "
                     f"{score['top_picks_passed']}/{score['ranked_groups']} |")
    lines += ["", "같은 기준 설계 및 조건에서 나온 여러 변화량을 함께 평가했으므로, "
              "각 변화량을 독립 회로 표본으로 해석하지 않는다.", ""]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "SOURCE_FOLDS_KO.md").write_text("\n".join(lines))
    d.write_json(destination / "source_folds.json", dict(by_domain=rows, pooled=pooled,
                 source_transients=dataset["physical_source_measurements"], examples=len(dataset["examples"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaigns", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.campaigns, args.output)
