"""Audit the graph-transfer comparison on the independently measured target."""
import argparse
from itertools import zip_longest
from pathlib import Path

from experiments.analyze_phase_feedback import CODES, score
from experiments.report_serdes_seven import fmt
from experiments.run_pdk_delta_transfer import (
    STRESS_HOLDOUT, STRESS_SLOTS, TARGET, development_frames, development_layout, final_report, stress_order,
)
from experiments.run_serdes_seven import fingerprint, mean, paired_vs, rank, read
from experiments.serdes_anchor_search import AnchorSearch, EARLY, SCHEDULES
from experiments.serdes_budget_checkpoints import checkpoint_locks, checkpoint_results
from experiments.serdes_phase_measure import BOUNDED_RX, MARGIN_MIN, PRIMARY_RX, PROBE_BITS, assess, d
from experiments.collect_tx_deltas import domains, initial
from experiments.tx_pdk_three_lane import cases_for

CALIBRATED_GENERATORS = {"calibrated_linear_directions", "backtracking_linear_directions"}
LINEAR_GENERATORS = {"constrained_linear_directions", *CALIBRATED_GENERATORS}


def verify(folder, protocol, lock, data, domain):
    rx_policy = protocol.get("rx_policy", PRIMARY_RX)
    proactive = protocol.get("center_transfer") == "proactive"
    generator = protocol.get("candidate_generation")
    directions = generator in LINEAR_GENERATORS
    source_guard = protocol.get("source_margin_guard") == "target_and_source_residual_minimum"
    screened = protocol.get("search_budget_allocation") in {"stress_first", "serial_stress_first"}
    stress_slots = set(protocol["holdout"].get("stress_slots", []))
    if stress_slots and stress_slots != set(STRESS_HOLDOUT):
        raise ValueError("Different held-out stress allocation")
    if d.file_hash(domain.model) != protocol["model_sha256"]:
        raise ValueError("Different target PDK model")
    if [(r["seed"], r["arm"]) for r in lock["runs"]] != [
            (s, arm) for s in protocol["seeds"] for arm in protocol["methods"]]:
        raise ValueError("Missing paired trial")
    dev_seeds = set()
    timing = {m: [] for m in protocol["methods"]}
    weights = {m: [] for m in protocol["methods"]}
    trials = []
    for row in lock["runs"]:
        seed, arm = row["seed"], row["arm"]
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        trials.append(run)
        if run["source_measurements"] != (0 if arm == TARGET else data["source_measurements"]):
            raise ValueError("Unexpected source cost")
        trace, checks = run["trace"], run["validation"]
        if len(checks) != len(SCHEDULES[EARLY]) or run["logical_target_calls"] != 96:
            raise ValueError("Unmatched target budget")
        stops = [r["after_search"] for r in checks]
        if screened:
            short_totals = [sum(len(r["measurement"]["packets"]) for r in trace[:n]) for n in stops]
            expected_calls = [40, 68, 96]
            valid_schedule = (stops[0] == 8 and stops[-1] == len(trace) and
                              [n + 8 * k for k, n in enumerate(short_totals, 1)] == expected_calls and
                              [r["cumulative_calls"] for r in checks] == expected_calls)
        else:
            valid_schedule = len(trace) == 18 and stops == list(SCHEDULES[EARLY])
        if not valid_schedule or [r["design"] for r in trace[:8]] != [x.tolist() for x in initial(domain, seed)]:
            raise ValueError("Unexpected schedule or initial designs")
        selected = min(checks, key=rank)
        if run["selected"] != selected or lock["designs"][row["design"]] != selected["design"]:
            raise ValueError("Frozen design differs from measurements")
        for visit in trace + checks:
            for packet in visit["measurement"]["packets"]:
                dev_seeds.update([packet["payload_seed"], *packet.get("probe_seeds", [])])
                if rx_policy == BOUNDED_RX and (packet.get("rx_policy") != rx_policy or (
                        "invalid" not in packet and not 16 <= packet["code"] <= 48)):
                    raise ValueError("Development packet was not scored with bounded RX")
        for visit in run["decisions"]:
            if visit["distance"] > visit["radius"] + 1e-12 or (arm == TARGET and any(visit["weights"])):
                raise ValueError("Target-only source leakage or out-of-radius candidate")
            if len(visit["weights"]) != (4 if stress_slots else 3) or any(
                    not 0 <= w <= 1 for w in visit["weights"]):
                raise ValueError("Invalid source mixture weights")
            first = 1 if directions else 0
            if stress_slots and (any(visit["weights"][first:3]) or
                                 (any(visit["weights"]) and visit["center_recovery"] == proactive)):
                raise ValueError("Source influenced a response outside the declared center-lane policy")
            if directions and (not 0 <= visit["direction_candidates"] <= 2 or
                               (visit["direction_selected"] and not visit["direction_candidates"])):
                raise ValueError("Inconsistent linear direction trace")
            if generator in CALIBRATED_GENERATORS and visit["direction_l1_budget"] is not None and (
                    not 0 < visit["direction_l1_budget"] <= visit["radius"] or
                    visit["step_l1"] > visit["direction_l1_budget"] + 1e-12 or
                    "direction_radius_after_short" not in visit):
                raise ValueError("Inconsistent calibrated direction trace")
            if generator == "backtracking_linear_directions" and visit["backtracked"]:
                step = visit["observed"]
                a = trace[visit["anchor"] - 1]["point"]
                b, c = (trace[i]["point"] for i in (step - 1, step))
                if not visit["center_recovery"] or max(abs(z - (x + y) / 2) for x, y, z in zip(a, b, c)) > 1e-12:
                    raise ValueError("Backtrack did not measure a half step in center-lane recovery")
            if source_guard and visit["source_margin_guarded"] and (arm == TARGET or visit["center_recovery"]):
                raise ValueError("Source guard influenced a target-only or center-recovery proposal")
            weights[arm].append(visit["weights"])
        timing[arm].append(run["timing"])
    episodes = data["measurements"]
    expected = {(i, key) for i in range(16) for key in lock["designs"]}
    if len(episodes) != len(expected) or set((r["channel"], r["design"]) for r in episodes) != expected:
        raise ValueError("Incomplete independent panel")
    ids = {p["seed"] for r in episodes for p in r["packets"]}
    if len(ids) != 112 or ids.intersection(dev_seeds):
        raise ValueError("Development and independent packets overlap")
    cases = {i: cases_for(domain, protocol["holdout"]["root"], i, 512, stress=i in stress_slots)
             for i in range(16)}
    for r in episodes:
        frames = r["packets"]
        if ([p["bits"] for p in frames] != [64]*3+[512]*4 or
                [p["seed"] for p in frames] != [p.seed for p in cases[r["channel"]]]):
            raise ValueError("Unexpected held-out packet length or identity")
        if stress_slots and any("invalid" not in frame and frame["correlated"] != case.correlated
                                for frame, case in zip(frames, cases[r["channel"]])):
            raise ValueError("Unexpected held-out correlation pattern")
        if any("invalid" in p for p in frames):
            actual = dict(all_pass=False, energy=None, reason="invalid_transient")
        else:
            actual = assess(frames[:3], frames[3:], (rx_policy,))[rx_policy]
        if r["measurement"] != actual:
            raise ValueError("Held-out result differs from mapped phase and curves")
    expected = final_report(lock, episodes, protocol["methods"])
    if any(value != data[key] for key, value in expected.items()):
        raise ValueError("Published summary differs from the raw episodes")
    if proactive:
        designs, rows = checkpoint_locks(trials, protocol["budget_checkpoints"])
        if rows != lock["checkpoints"] or any(lock["designs"][key] != value for key, value in designs.items()):
            raise ValueError("Budget checkpoint selected a design outside its measurement prefix")
        refs = {r["seed"]: r for r in expected["initial_reference"]}
        if checkpoint_results(rows, episodes, refs, 16) != data["budget_checkpoints"]:
            raise ValueError("Budget checkpoint summary differs from its independent measurements")
    return timing, weights


def verify_bounded_development(folder, protocol, lock, data, domain):
    root = protocol["development"]["root"]
    indices = protocol["development"]["indices"]
    layout = protocol["development"].get("layout", development_layout(root, indices))
    stage_frames = development_frames(domain, layout)
    stress_slots = tuple(i for i, (_, _, stress) in enumerate(layout) if stress)
    if stress_slots and stress_slots != STRESS_SLOTS:
        raise ValueError("Different development stress allocation")

    first_checks = {row["seed"]: row for row in lock["initial"]}
    selections = {m: {} for m in protocol["methods"]}
    files = set()
    allocation = protocol.get("search_budget_allocation")
    screened = allocation in {"stress_first", "serial_stress_first"}
    for row in lock["runs"]:
        seed, arm = row["seed"], row["arm"]
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        trace, checks = run["trace"], run["validation"]
        allowed_slots = {STRESS_SLOTS}
        if allocation == "serial_stress_first":
            allowed_slots.add(stress_order(trace, STRESS_SLOTS)[:1])
        first = first_checks[seed]
        optimizer = AnchorSearch(seed, stress_slots=stress_slots)
        anchor = optimizer.validate(trace[:8], [])
        if (checks[0]["design"] != anchor or fingerprint(anchor) != first["design"] or
                checks[0]["measurement"]["feasible"] != first["development_pass"]):
            raise ValueError("Initial long-check rule or common reference changed")
        selections[arm][seed] = [fingerprint(visit["design"]) for visit in trace[8:]]
        if stress_slots:
            long_checks = {c["after_search"]: c["measurement"] for c in checks}
            for previous, decision in enumerate(run["decisions"], 8):
                short_margin = optimizer.stress_margin(trace[previous - 1]["measurement"]) if previous > 8 else None
                long = optimizer.response(long_checks[previous]) if previous in long_checks else None
                short_failed = short_margin is not None and short_margin < MARGIN_MIN
                if decision["center_recovery"] != (short_failed or optimizer.stress_failed(long)):
                    raise ValueError("Recovery trigger differs from observed stress center margins")
        for stage, visits in (("search", trace), ("validation", checks)):
            for visit in visits:
                measurement = visit["measurement"]
                packets = measurement["packets"]
                slots = measurement.get("packet_slots", list(range(len(stage_frames[stage]))))
                if "packet_slots" in measurement and (
                        not screened or stage != "search" or tuple(slots) not in allowed_slots or
                        measurement["labels"] is not None or measurement["feasible"] or
                        measurement.get("screen_reason") != ("budget" if all(
                            p.get("all_pass", False) for p in packets) else "stress")):
                    raise ValueError("Invalid early stress rejection")
                if len(packets) != len(slots):
                    raise ValueError("Missing measured development packet")
                key = fingerprint(visit["design"])
                for i, p in zip(slots, packets):
                    frames = stage_frames[stage][i]
                    payload, probe_seeds = frames[-1], [case.seed for case in frames[:3]]
                    path = folder / "dev" / stage / f"{key}-{i}.json"
                    files.add(path)
                    if p != read(path) or p["design"] != visit["design"] or p["payload_seed"] != payload.seed:
                        raise ValueError("Development packet provenance differs from its scored trial")
                    if "invalid" in p:
                        continue
                    if p["probe_seeds"] != probe_seeds or p["training_bits_per_lane"] != len(probe_seeds) * PROBE_BITS:
                        raise ValueError("Development packet used a different RX training budget")
                    if stress_slots and (p["correlated"] != payload.correlated or
                                         len(p["lane_margins"]) != 3 or min(p["lane_margins"]) != p["margin"]):
                        raise ValueError("Recorded per-lane margin differs from scored stress packet")
    if (files != set((folder / "dev").glob("*/*.json")) or
            len(files) != data["physical_target_measurements"] or
            data["logical_target_measurements"] != 96 * len(lock["runs"])):
        raise ValueError("Development SPICE accounting differs from its raw records")
    return selections


def bounded_comparisons(folder, protocol, lock, data, domain):
    selections = verify_bounded_development(folder, protocol, lock, data, domain)
    methods, seeds = protocol["methods"], protocol["seeds"]
    finals = {(r["arm"], r["seed"]): r["design"] for r in lock["runs"]}
    comparisons = []
    for i, reference in enumerate(methods[:-1]):
        paired = paired_vs(data["per_seed"], reference)
        for method in methods[i + 1:]:
            pairs = paired[method]
            deltas = [p["delta_tx_pj_bit"] for p in pairs if p["delta_tx_pj_bit"] is not None]
            comparisons.append(dict(
                reference=reference, method=method, qualified_pairs=len(deltas), mean_delta=mean(deltas),
                same_final=sum(finals[reference, seed] == finals[method, seed] for seed in seeds),
                changed_proposals=sum(a != b for seed in seeds
                                      for a, b in zip_longest(selections[reference][seed], selections[method][seed])),
                proposal_slots=sum(max(len(selections[reference][seed]), len(selections[method][seed])) for seed in seeds),
                pairs=pairs,
            ))
    return comparisons


def phase_failure_diagnostics(episodes):
    channels = {}
    for row in episodes:
        observed = row["measurement"]
        if observed["all_pass"]:
            continue
        channel = channels.setdefault(row["channel"], dict(failures=0, invalid=0, recoverable=0,
                                                           best_worst_margin=None))
        channel["failures"] += 1
        if "reason" in observed:
            channel["invalid"] += 1
            continue
        payload = {"validation": row["packets"][3:]}
        fixed_scores = [score(payload, i) for i in range(len(CODES))]
        best = max(r["margin"] for r in fixed_scores)
        previous = channel["best_worst_margin"]
        channel["best_worst_margin"] = best if previous is None else max(previous, best)
        channel["recoverable"] += any(r["all_pass"] for r in fixed_scores)
    return dict(sorted(channels.items()))


def stress_diagnostics(folder, protocol, lock, data):
    directions = protocol.get("candidate_generation") in LINEAR_GENERATORS
    stress_slots = set(protocol["holdout"]["stress_slots"])
    proactive = protocol.get("center_transfer") == "proactive"
    channels = {(r["design"], r["channel"]): r["measurement"] for r in data["measurements"]}
    counters = {arm: dict(attempts=0, recovered=0, source_active=0, stress_passed=0,
                          stress_complete=0, stress_total=0) for arm in protocol["methods"]}
    for row in lock["runs"]:
        arm, seed = row["arm"], row["seed"]
        target = counters[arm]
        scores = [channels[row["design"], i]["all_pass"] for i in stress_slots]
        target["stress_passed"] += sum(scores)
        target["stress_complete"] += all(scores)
        target["stress_total"] += len(scores)
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        stop68 = run["validation"][1]["after_search"] if proactive else 13
        if proactive:
            target.setdefault("proactive_source_active", 0)
            target.setdefault("proactive_source_active_to68", 0)
        for decision in run["decisions"]:
            if directions:
                target["direction_proposals"] = target.get("direction_proposals", 0) + decision["direction_candidates"]
                target["direction_selections"] = target.get("direction_selections", 0) + decision["direction_selected"]
            if proactive and not decision["center_recovery"] and (
                    any(decision["weights"]) or decision.get("source_margin_guarded", False)):
                target["proactive_source_active"] += 1
                target["proactive_source_active_to68"] += decision["observed"] < stop68
            if not decision["center_recovery"]:
                continue
            target["attempts"] += 1
            margin = decision["observed_stress_center_margin"]
            target["recovered"] += margin is not None and margin >= MARGIN_MIN
            target["source_active"] += decision["weights"][-1] > 0.
    return counters


def checkpoint_table(checkpoints):
    lines = ["", "## 68회와 96회에서 확정한 TX", "",
             "| 방법 | 타깃 SPICE | 완전 통과 | 채널 통과 | TX pJ/bit | 초기 대비 절감 중앙값 | "
             "96회 타깃 전용 이하 에너지 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in checkpoints["aggregate"]:
        reduction = "—" if r["median_reduction"] is None else f"{100*r['median_reduction']:.2f}%"
        lines.append(f"| {r['method']} | {r['budget']} | {r['qualified']}/{r['seeds']} | "
                     f"{r['passed']}/{16*r['seeds']} | {fmt(r['tx_pj_bit'])} | {reduction} | "
                     f"{r['energy_no_higher_than_control96']}/{r['common_qualified_with_control96']} |")
    lines += ["", "마지막 열은 두 설계가 해당 seed에서 모두 완전 통과한 경우의 대응 비교다. "
              "68회 TX는 두 번째 긴 검사까지의 기록으로 확정했다.", "",
              "| seed | 68회 타깃 전용이 96회 기준 도달 | 68회 전이가 96회 기준 도달 | 68회 전이 Δ TX pJ/bit |",
              "|---:|---|---|---:|"]
    for r in checkpoints["paired68"]:
        control = "도달" if r["control68_reaches_control96"] else "미달"
        transfer = "도달" if r["transfer68_reaches_control96"] else "미달"
        lines.append(f"| {r['seed']} | {control} | {transfer} | "
                     f"{fmt(r['transfer_minus_control68'], sign=True)} |")
    return lines


def report(folder, models, output, gf):
    protocol, lock, data = [read(folder / name) for name in ("protocol.json", "locked.json", "summary.json")]
    domain = domains(gf)[protocol["domain"]]
    timing, weights = verify(folder, protocol, lock, data, domain)
    source = read(models / "protocol.json")
    if protocol["source"]["protocol"] != d.file_hash(models / "protocol.json"):
        raise ValueError("Target trial and source fit protocol differ")
    seen = set(source["train_domains"] + source["validation_domains"])
    proactive = protocol.get("center_transfer") == "proactive"
    if proactive and (source.get("response_margin") != "center_lane" or
                      source["response_root"] != protocol["source"]["response_root"] or
                      source["response_root"] in {protocol["holdout"]["root"],
                                                  *(r[0] for r in protocol["development"]["layout"])}):
        raise ValueError("Proactive score lacks independent, directly measured source center labels")
    if any(p == domain.process or t == domain.topology for p, t in (name.split("_", 1) for name in seen)):
        raise ValueError("Source folds are not independent of the target design domain")
    validation = {}
    for m in protocol["methods"]:
        if m != TARGET:
            directory = models / m
            complete = read(directory / "complete.json")
            if protocol["source"]["weights"][m] != d.file_hash(directory / "weights.pt") or any(
                    d.file_hash(directory / name) != digest for name, digest in complete["files"].items()):
                raise ValueError(f"Source model used in evaluation differs for {m}")
            rows = read(directory / "validation.json")
            validation[m] = min(rows, key=lambda r: (r["false_pass_rate"], r["mse"]))
    lines = [
        "# 교차 PDK·TX 사이징 변화량 전이", "",
        f"타깃은 {domain.name}이며, 소스 모델 학습과 체크포인트 선택에는 "
        f"{', '.join(sorted(seen))}의 실측만 사용했다. 각 방법·seed는 초기점 8개와 타깃 SPICE 96회를 공유한다. "
        "완전 통과는 개발 긴 검증과 독립 16채널을 모두 통과한 경우다.", "",
        "| 방법 | 개발 통과 | 완전 통과 | 독립 채널 통과 | 완전 통과 TX pJ/bit | "
        "초기 참조와 적격 쌍 | 참조 대비 TX 절감 중앙값 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    bounded = protocol.get("rx_policy") == BOUNDED_RX
    stress = bool(protocol["holdout"].get("stress_slots"))
    direct = bounded_comparisons(folder, protocol, lock, data, domain) if bounded else None
    phase_failures = phase_failure_diagnostics(data["measurements"]) if bounded else None
    repairs = stress_diagnostics(folder, protocol, lock, data) if stress else None
    if bounded:
        lines[2] += " 개발과 독립 시험 모두 세 관측(16·32·48) 범위 안에서만 포물선 보정 코드를 선택했다."
    if stress:
        lines[0] = "# 교차 PDK SerDes 중앙 레인 누화 마진 복구"
        lines[2] += " 개발 조건 두 개와 독립 채널 여덟 개를 높은 전송률·강한 결합 조건으로 구성했다."
    if proactive:
        lines[0] = "# 교차 PDK SerDes 중앙 레인 변화량과 68회 탐색"
        lines[2] += " 전이 모델은 소스에서 실측한 중앙 레인 마진 변화량으로 에너지 절감 후보를 미리 순위화했다."
    if protocol.get("candidate_generation") in LINEAR_GENERATORS:
        lines[0] = "# 제약을 만족하는 사이징 방향과 68회 탐색"
        lines[2] += (" 두 방법 모두 에너지를 줄이는 선형 방향을 추가하고, 전이군은 "
                     "실측 오차가 감소할 때 소스 에너지와 중앙 마진 민감도를 합쳤다.")
    if protocol.get("candidate_generation") in CALIBRATED_GENERATORS:
        lines[2] += " 선형 후보는 짧은 패킷과 긴 패킷의 마진을 따로 제한하고, 짧은 SPICE 실측에 맞춰 총 변화량을 조정했다."
    if protocol.get("candidate_generation") == "backtracking_linear_directions":
        lines[2] += " 에너지 감소와 중앙 마진 미달이 함께 관측되면 같은 기준점에서 절반의 이동을 다음 탐색에서 확인했다."
    if protocol.get("source_margin_guard") == "target_and_source_residual_minimum":
        lines[2] += " 전이 탐색의 스트레스 중앙 마진에는 타깃 회귀와 소스 보정 회귀 중 낮은 값을 사용했다."
    if protocol.get("search_budget_allocation") == "stress_first":
        lines[2] += " 두 스트레스 패킷을 먼저 사용했고 미달 후보에서 아낀 일반 패킷 호출을 다음 후보에 썼다."
    if protocol.get("search_budget_allocation") == "serial_stress_first":
        lines[2] += " 초기 설계에서 더 자주 실패한 스트레스 패킷부터 하나씩 평가하고, 미달 시 남은 호출을 다음 후보에 썼다."
    n = len(protocol["seeds"])
    for method, r in data["methods"].items():
        v = r["median_initial_energy_reduction"]
        rate = "—" if v is None else f"{100*v:.2f}%"
        lines.append(f"| {method} | {r['dev_pass']}/{n} | {r['qualified_seeds']}/{n} | "
                     f"{r['channel_pass']}/{16*n} | {fmt(r['qualified_tx_pj_bit'])} | "
                     f"{r['initial_reference_pairs']}/{n} | {rate} |")
    if proactive:
        lines += checkpoint_table(data["budget_checkpoints"])
    rows = []
    for method, pairs in data["paired_vs_target"].items():
        deltas = [r["delta_tx_pj_bit"] for r in pairs if r["delta_tx_pj_bit"] is not None]
        rows.append(dict(method=method, qualified_pairs=len(deltas), mean_delta=mean(deltas)))
    if bounded:
        lines += ["", "| 방법 | 비교 기준 | 완전 통과 쌍 | 평균 Δ TX pJ/bit | 바뀐 제안 | 동일 최종 TX |",
                  "|---|---|---:|---:|---:|---:|"]
        for r in direct:
            lines.append(f"| {r['method']} | {r['reference']} | {r['qualified_pairs']}/{n} | "
                         f"{fmt(r['mean_delta'], sign=True)} | {r['changed_proposals']}/{r['proposal_slots']} | "
                         f"{r['same_final']}/{n} |")
        lines += ["", "각 쌍의 에너지 차이는 두 방법이 모두 완전 통과한 seed에서 계산했다. "
                  "제안 차이는 동일 seed의 같은 순번에서 치수가 달라진 횟수다.", "",
                  "| seed | 방법 | 긴 검증 통과 | 독립 채널 통과 | 독립 TX pJ/bit |",
                  "|---:|---|---:|---:|---:|"]
        for r in data["per_seed"]:
            dev = "통과" if r["development_pass"] else "실패"
            lines.append(f"| {r['seed']} | {r['arm']} | {dev} | {r['passed']}/16 | {fmt(r['tx_pj_bit'])} |")
        references = data["initial_reference"]
        distinct = len({r["design"] for r in references})
        qualified = sum(r["development_pass"] and r["all_pass"] for r in references)
        lines += ["", f"첫 긴 검증의 참조 TX는 {n}개 seed에서 {distinct}종이었다. "
                  f"이 참조는 {qualified}/{n}개 seed에서 개발과 독립 채널을 모두 통과했다."]
        schedule = "40·68·96회" if protocol.get("search_budget_allocation") else "후보 8·13·18개 이후"
        lines += ["", f"새 비교의 모든 방법에 첫 초기점 선택 규칙과 긴 검증 시점({schedule})을 공통 적용했다. "
                  "전이 방법의 차이는 전체 전략에 해당하며, 대조 손실 자체의 효과는 같은 그래프 모델을 "
                  "사용한 회귀 버전과의 대응 비교가 필요하다."]
        if stress:
            lines += ["", "## 중앙 레인 복구와 독립 스트레스 조건", "",
                      "| 방법 | 복구 제안 | 중앙 마진 회복 | 양의 소스 가중치 | 스트레스 채널 통과 | "
                      "스트레스 8채널 모두 통과 |",
                      "|---|---:|---:|---:|---:|---:|"]
            for arm, r in repairs.items():
                lines.append(f"| {arm} | {r['attempts']} | {r['recovered']}/{r['attempts']} | "
                             f"{r['source_active']}/{r['attempts']} | {r['stress_passed']}/{r['stress_total']} | "
                             f"{r['stress_complete']}/{n} |")
            lines += ["", "실패 후 제안한 후보가 짧은 스트레스 검사에서 중앙 마진 0.08 V/VDD에 도달하면 "
                      "회복으로 센다. 독립 채널 통과에는 오버슈트와 비트 오류를 포함한 모든 기준을 적용한다."]
            if proactive:
                used = repairs["contrast"]
                lines += ["", f"양의 소스 가중치를 쓴 일반 제안은 68회까지 "
                          f"{used['proactive_source_active_to68']}개, 전체에서 {used['proactive_source_active']}개였다."]
                if protocol.get("candidate_generation") in LINEAR_GENERATORS:
                    lines += ["", "| 방법 | 추가 선형 후보 수 | 실제 측정에 선택된 선형 후보 수 |",
                              "|---|---:|---:|"]
                    for arm, row in repairs.items():
                        lines.append(f"| {arm} | {row['direction_proposals']} | {row['direction_selections']} |")
        if phase_failures:
            lines += ["", "## 독립 검증에서 실패한 채널", "",
                      f"독립 패킷의 저장 파형을 코드 {CODES[0]}–{CODES[-1]} 전체에서 재채점했다. "
                      "각 설계·채널에 한 코드를 고정해 네 512비트 페이로드에 적용했다. "
                      "최고 마진은 실패 설계와 위상 코드 중에서 가장 높은 최악 레인·패킷 마진이다. "
                      "이 사후 진단에는 독립 페이로드를 사용했다.", "",
                      "| 채널 인덱스 | 실패 설계 | 유효 파형 | 다른 고정 코드로 통과 가능 | 최고 마진 (V/VDD) |",
                      "|---:|---:|---:|---:|---:|"]
            for index, r in phase_failures.items():
                valid = r["failures"] - r["invalid"]
                lines.append(f"| {index} | {r['failures']} | {valid} | {r['recoverable']} | "
                             f"{fmt(r['best_worst_margin'])} |")
    else:
        lines += ["", "| 타깃 전용 대비 | 완전 통과 쌍 | 평균 Δ TX pJ/bit |", "|---|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['method']} | {r['qualified_pairs']}/{n} | {fmt(r['mean_delta'], sign=True)} |")
    lines += ["", "## 소스 검증과 실측 비용", "",
              "| 모델 | 선택 epoch | 거짓 합격 비율 | 표준화 변화량 MSE | 선택 후보 실제 통과율 |",
              "|---|---:|---:|---:|---:|"]
    for name, r in validation.items():
        lines.append(f"| {name} | {r['epoch']} | {r['false_pass_rate']:.4f} | {r['mse']:.4f} | "
                     f"{r['top_pick_pass_rate']:.4f} |")
    response_labels = "에너지 / 마진 / 오버슈트 / 중앙 마진" if stress else "에너지 / 마진 / 오버슈트"
    lines += ["", f"| 모델 | 제안 수 | 평균 소스 가중치 ({response_labels}) |",
              "|---|---:|---|"]
    for mode, values in weights.items():
        averages = " / ".join(f"{mean(column):.3f}" for column in zip(*values))
        lines.append(f"| {mode} | {len(values)} | {averages} |")
    lines += ["", f"선행 소스 비용 {data['source_measurements']:,}회, 타깃 개발 논리 "
              f"{data['logical_target_measurements']:,}회 및 고유 물리 {data['physical_target_measurements']:,}회, "
              f"독립 검증 {data['physical_holdout_transients']:,}회.",
              "TX pJ/bit는 페이로드 중 적분한 공급 에너지다. 같은 독립 16채널을 모든 seed가 공유한다.", ""]
    output.mkdir(parents=True, exist_ok=True)
    (output / "RESULTS_KO.md").write_text("\n".join(lines))
    comparison = dict(methods=data["methods"], paired=rows, validation=validation,
                      per_seed=data["per_seed"], timing=timing, weights=weights,
                      summary_sha256=d.file_hash(folder / "summary.json"))
    if bounded:
        comparison["all_pairs"] = direct
        comparison["phase_failures"] = phase_failures
        comparison["initial_reference"] = data["initial_reference"]
    if stress:
        comparison["stress"] = repairs
    if proactive:
        comparison["budget_checkpoints"] = data["budget_checkpoints"]
    d.write_json(output / "comparison.json", comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gf-model", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.models, args.output, args.gf_model)
