"""Audit and report the matched seven-method 3-lane SerDes benchmark."""
import argparse
from pathlib import Path

import numpy as np

from experiments.run_serdes_seven import (
    ARMS, HOLDOUT_CHANNELS, PRIMARY_RX, RX_POLICIES, SEEDS, SOURCE_CALLS, mean, read,
)
from experiments.serdes_phase_measure import MARGIN_MIN, OVERSHOOT_MAX, d


NAMES = dict(zip(ARMS, ("제약 BO", "SCBO", "DNN-Opt", "KATO", "MLP200",
                        "무작위 소스 매핑", "elite 소스 매핑")))
RX_NAMES = dict(zip(RX_POLICIES, ("무보정", "그리드", "포물선")))


def audit(data, protocol, locks):
    episodes = {(r["channel"], r["design"]): r for r in data["holdout_rows"]}
    expected = {(i, key) for i in range(HOLDOUT_CHANNELS) for key in locks["designs"]}
    if len(episodes) != len(data["holdout_rows"]) or set(episodes) != expected:
        raise ValueError("Duplicate or missing holdout episode")
    if data["physical_holdout_transients"] != 7 * len(expected):
        raise ValueError("Holdout SPICE count differs")
    for (i, _), row in episodes.items():
        if (row["context"]["lane0"]["inductance_nh"] == 0) != (i % 2 == 0):
            raise ValueError("Unexpected RC/RLC allocation")
        probes, validation = row["probe"], row["validation"]
        if [p["bits"] for p in probes + validation] != [64] * 3 + [512] * 4:
            raise ValueError("Packet length or count differs")
        for method, result in row["methods"].items():
            phase = (result["code"] - 8) // 4
            if not 0 <= phase < 13 or result["code"] != 8 + 4 * phase:
                raise ValueError("Out-of-range phase")
            passes = sum(
                all(lane[phase] >= MARGIN_MIN for lane in packet["margin"])
                and all(lane[phase] == 0 for lane in packet["errors"])
                and packet["overshoot"] <= OVERSHOOT_MAX
                for packet in validation
            )
            if (passes, passes == 4) != (result["passes"], result["all_pass"]):
                raise ValueError("Reconstructed packet and channel pass differs")
            codes = [] if method == "fixed32" else [16, 32, 48]
            if result["probes"] != codes:
                raise ValueError("Wrong probe code budget")
            np.testing.assert_allclose(result["energy"], mean(p["energy"] for p in validation),
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(result["training_tx_pj_link"],
                                       sum(3 * p["bits"] * p["energy"] for p in probes[:len(codes)]),
                                       rtol=0, atol=1e-12)
    seeds, arms = protocol["seeds"], protocol["arms"]
    if [(s["seed"], s["arm"]) for s in data["per_seed"]] != [(s, a) for s in seeds for a in arms]:
        raise ValueError("Missing paired search seed/method")
    source = protocol["source"]
    if source is not None and (len(set(source["indices"])) != len(source["indices"]) or
            len(source["indices"]) * source["measurements_per_design"] != 200):
        raise ValueError("Wrong source panel size or design duplication")
    return episodes


def paired(data, episodes):
    per_seed = {(r["seed"], r["arm"]): r["design"] for r in data["per_seed"]}
    result = {}
    for arm in ARMS[1:]:
        comparisons = []
        for seed in SEEDS:
            keys = [per_seed[seed, tag] for tag in (ARMS[0], arm)]
            pairs = [[episodes[i, key]["methods"][PRIMARY_RX] for key in keys]
                     for i in range(HOLDOUT_CHANNELS)]
            comparisons.append(dict(
                seed=seed,
                add=sum(new["all_pass"] and not old["all_pass"] for old, new in pairs),
                lose=sum(old["all_pass"] and not new["all_pass"] for old, new in pairs),
                common=sum(old["all_pass"] and new["all_pass"] for old, new in pairs),
                common_delta_tx_pj_bit=mean(new["energy"] - old["energy"] for old, new in pairs
                                            if old["all_pass"] and new["all_pass"]),
            ))
        result[arm] = comparisons
    return result


def fmt(value, sign=False):
    if value is None:
        return "—"
    return f"{value:+.5f}" if sign else f"{value:.5f}"


def cost_choices(data, locks):
    options = []
    for key, evaluation in data["by_design"].items():
        owners = [{"seed": r["seed"], "arm": r["arm"]} for r in locks["runs"] if r["design"] == key]
        for method, row in evaluation.items():
            if row["all_pass"]:
                options.append(dict(design=key, owners=owners, rx=method,
                                    tx_pj_bit=row["tx_pj_bit"], training_tx_pj_link=row["training_tx_pj_link"]))

    def best(group, bits):
        costs = [dict(row, total_tx_pj_bit=row["tx_pj_bit"] + row["training_tx_pj_link"] / (3 * bits))
                 for row in group]
        return min(costs, key=lambda r: (r["total_tx_pj_bit"], r["design"]), default=None)

    return dict(by_rx_2048={p: best([r for r in options if r["rx"] == p], 2048) for p in RX_POLICIES},
                across_rx={str(bits): best(options, bits) for bits in (256, 512, 2048)})


def owner_label(row):
    return ", ".join(f"{NAMES[r['arm']]} {r['seed']}" for r in row["owners"]) or "고구동 기준"


def plot(data, path):
    import matplotlib.pyplot as plt

    english_names = ("Constrained BO", "SCBO", "DNN-Opt", "KATO", "MLP200",
                     "Random source mapping", "Elite source mapping", "High-drive reference")
    fig, ax = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    for index, arm in enumerate(ARMS):
        rows = [r for r in data["per_seed"] if r["arm"] == arm]
        for seed_index, row in enumerate(rows):
            marker = ("o", "s", "^")[seed_index]
            color = ("#1268a0", "#ac5012", "#567639")[seed_index]
            label = f"Seed {row['seed']}" if index == 0 else "_nolegend_"
            shift = .22 * (seed_index - 1)
            ax.scatter(row["tx_pj_bit"], index + shift, marker=marker, label=label,
                       facecolors=color if row["all_pass"] else "white", edgecolors=color,
                       linewidth=1.3, s=50, zorder=3)
            if not row["all_pass"]:
                ax.annotate(f"{row['passed']}/16", (row["tx_pj_bit"], index + shift),
                            xytext=(7, 0), textcoords="offset points", va="center", color="#444444",
                            fontsize=8)
    ref = data["baseline"][PRIMARY_RX]
    ax.scatter(ref["tx_pj_bit"], len(ARMS), marker="*", s=125, color="#333333", zorder=4)
    ax.annotate(f"{ref['passed']}/16", (ref["tx_pj_bit"], len(ARMS)), xytext=(8, 0),
                textcoords="offset points", va="center", color="#444444", fontsize=8)
    ax.set(xlabel="TX payload energy (pJ/bit)", ylim=(7.7, -.65))
    ax.set_yticks(np.arange(len(english_names)), labels=english_names)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, loc="upper center", title="Filled seed markers pass 16/16")
    ax.set_title("Three-lane SerDes · common quadratic RX calibration", loc="left")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report(path, out):
    protocol, locks, data = [read(path / name) for name in ("protocol.json", "locked.json", "summary.json")]
    if d.file_hash(path / "locked.json") != data["locked_sha256"]:
        raise ValueError("Frozen TX lock differs from the report input")
    diffs = paired(data, audit(data, protocol, locks))
    choices = cost_choices(data, locks)
    lines = [
        "# 누화 3레인 SerDes의 7개 TX 사이징 방법", "",
        "동일한 포물선 위상 보정과 레인당 192비트를 모든 방법에 적용했다. "
        "채널 하나를 통과하려면 512비트 패킷 네 개의 3개 레인 모두 "
        "마진 ≥ 0.08 V/VDD, 중심 오류 0, 오버슈트 ≤ 0.20 VDD를 만족해야 한다.", "",
        "| 방법 | 개발 통과 seed | 독립 16채널 전부 통과 seed | 개발·독립 모두 통과 seed | "
        "채널 통과 합계 | 개발·독립 모두 통과한 설계 TX pJ/bit | 모든 설계 TX pJ/bit |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        row = data["methods"][arm]
        lines.append(f"| {NAMES[arm]} | {row['development_pass_seeds']}/3 | "
                     f"{row['holdout_all_pass_seeds']}/3 | {row['qualified_seeds']}/3 | "
                     f"{row['channel_pass']}/48 | {fmt(row['qualified_tx_pj_bit'])} | "
                     f"{fmt(row['all_design_tx_pj_bit'])} |")
    reference = data["baseline"][PRIMARY_RX]
    lines += [
        "", f"고구동 기준은 같은 보정에서 {reference['passed']}/16채널, "
        f"{reference['tx_pj_bit']:.5f} pJ/bit였다. 세 탐색 seed는 같은 독립 채널 16개를 공유했다.",
        "", "![탐색 seed별 TX 에너지와 홀드아웃 통과 여부](TRADEOFF.png)",
        "", "## 같은 채널에서 제약 BO와 비교", "",
        "| 방법 | 탐색 seed | 추가 통과 | 새 실패 | 둘 다 통과한 채널 | "
        "둘 다 통과한 채널에서 BO 대비 Δ TX pJ/bit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, comparisons in diffs.items():
        for row in comparisons:
            lines.append(f"| {NAMES[arm]} | {row['seed']} | {row['add']} | {row['lose']} | "
                         f"{row['common']} | {fmt(row['common_delta_tx_pj_bit'], sign=True)} |")
    lines += [
        "", "## 고정한 송신기의 수신 보정 교차 평가", "",
        "| 방법 | 무보정 통과 | 그리드 통과 | 포물선 통과 | 세 훈련 패킷 TX pJ (3레인) | "
        "보정 포함 TX pJ/bit (레인당 2,048비트) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        values = [data["by_design"][r["design"]] for r in data["per_seed"] if r["arm"] == arm]
        counts = " | ".join(f"{sum(v[name]['passed'] for v in values)}/48" for name in RX_POLICIES)
        cost = mean(v[PRIMARY_RX]["training_tx_pj_link"] for v in values)
        effective = mean(v[PRIMARY_RX]["tx_pj_bit"] for v in values) + cost / (3 * 2_048)
        lines.append(f"| {NAMES[arm]} | {counts} | {cost:.2f} | {effective:.5f} |")
    lines += [
        "", "같은 TX와 채널의 페이로드 파형을 모든 RX 정책이 공유한다. "
        "그리드와 포물선은 세 훈련 관측도 공유한다. 표의 비용은 훈련 중 세 TX의 공급 에너지다. "
        "보정 포함 열은 페이로드 2,048비트/레인마다 한 번 보정하는 경우다. "
        "수신기와 마진 모니터의 전력은 모델 범위 밖이다.", "",
        "## 보정 비용을 포함한 동결 설계의 사후 비교", "",
        "16채널을 모두 통과한 조합에서 TX 페이로드 pJ/bit에 훈련 TX pJ ÷ 총 페이로드 비트 수를 더했다. "
        "이 표는 이미 동결한 후보의 사후 비용 비교다. 새 채널에 적용할 공동 설계 선택 규칙은 별도의 독립 시험이 필요하다.", "",
        "| 레인당 페이로드 비트/1회 보정 | 최저 비용 조합의 TX | RX | 페이로드 TX pJ/bit | 훈련 포함 TX pJ/bit |",
        "|---:|---|---|---:|---:|",
    ]
    for bits, row in choices["across_rx"].items():
        if row is not None:
            lines.append(f"| {bits} | {owner_label(row)} | {RX_NAMES[row['rx']]} | "
                         f"{fmt(row['tx_pj_bit'])} | {fmt(row['total_tx_pj_bit'])} |")
    lines += [
        "", "| RX 규칙 | 전 채널 통과 중 최저 비용 TX | 페이로드 TX pJ/bit | "
        "훈련 포함 TX pJ/bit (레인당 2,048비트) |",
        "|---|---|---:|---:|",
    ]
    for policy, row in choices["by_rx_2048"].items():
        if row is not None:
            lines.append(f"| {RX_NAMES[policy]} | {owner_label(row)} | "
                         f"{fmt(row['tx_pj_bit'])} | {fmt(row['total_tx_pj_bit'])} |")
    lines += [
        "",
        "## 측정 회계", "",
        f"타깃 개발은 seed·방법당 96회, 총 {data['logical_development_transients']:,}회였다. "
        f"같은 설계·채널·패킷을 공유한 뒤 개발 물리 transient는 "
        f"{data['physical_development_transients']:,}회, 동결 이후 독립 검증은 "
        f"{data['physical_holdout_transients']:,}회였다. "
        f"전이 4개 방법은 동일한 50개 소스 설계의 기존 {SOURCE_CALLS['mlp200']}회 측정을 사용했다.", "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS_KO.md").write_text("\n".join(lines))
    keep = ("methods", "per_seed", "by_design", "baseline", "locked_sha256",
            "logical_development_transients", "physical_development_transients", "physical_holdout_transients")
    d.write_json(out / "comparison.json", dict({k: data[k] for k in keep}, paired_vs_bo=diffs,
                 posthoc_cost_choices=choices,
                 summary_sha256=d.file_hash(path / "summary.json")))
    plot(data, out / "TRADEOFF.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.run, args.output)


if __name__ == "__main__":
    main()
