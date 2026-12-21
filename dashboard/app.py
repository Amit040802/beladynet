"""BeladyNet dashboard: ``make demo`` (or ``streamlit run dashboard/app.py``).

Tab 1 runs the C++ simulator live for a chosen workload and cache configuration.
Tab 2 shows the design-space exploration (Pareto front) from results/.
Tab 3 shows the headline held-out results from results/.
"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from beladynet import config, paths
from beladynet.dse import latency
from beladynet.sim import Job, run_batch, to_frame

POLICIES = {
    "lru": ("LRU", "#257de0"),
    "srrip": ("SRRIP", "#f47230"),
    "hawkeye": ("Hawkeye rule", "#00b894"),
    "learned": ("Learned (BeladyNet)", "#f2a600"),
    "belady": ("Belady (optimal)", "#ee7fac"),
}

st.set_page_config(page_title="BeladyNet", layout="wide")
st.title("BeladyNet")
st.caption("Learned near-optimal cache replacement: C++ simulator + PyTorch predictors")

exp = config.load()


def chosen_variant() -> str | None:
    f = paths.RESULTS / "headline.json"
    return json.loads(f.read_text())["chosen_variant"] if f.exists() else None


@st.cache_data(show_spinner="Simulating ...")
def simulate(
    workload: str, levels: str, inclusive: bool, policies: tuple[str, ...]
) -> pd.DataFrame:
    variant = chosen_variant()
    jobs = []
    for p in policies:
        model = paths.MODELS / f"{variant}.txt" if p == "learned" and variant else None
        jobs.append(
            Job.default(
                workload, p, levels=levels, inclusive=inclusive, model=model, extra={"policy": p}
            )
        )
    return to_frame(run_batch(jobs))


tab_sim, tab_dse, tab_res = st.tabs(["Simulate", "Design-space exploration", "Results"])

with tab_sim:
    if not any(paths.TRACES.glob("*.trc")):
        st.warning("No traces found. Run `make traces` (or `make all`) first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        workload = c1.selectbox(
            "Workload",
            exp.workloads,
            index=list(exp.workloads).index(exp.test[0]),
            format_func=lambda w: f"{w} ({exp.split_of(w)})",
        )
        l1 = c2.select_slider("L1 size / ways", ["8K:4", "16K:4", "16K:8", "32K:8"], "16K:4")
        l2 = c3.select_slider(
            "L2 size / ways", ["none", "32K:8", "64K:8", "128K:8", "128K:16"], "64K:8"
        )
        llc = c4.select_slider(
            "LLC size / ways",
            ["128K:8", "128K:16", "256K:16", "512K:16", "1M:16", "1M:32"],
            "256K:16",
        )
        inclusive = st.checkbox("Inclusive LLC", value=False)
        available = [p for p in POLICIES if p != "learned" or chosen_variant()]
        policies = st.multiselect(
            "LLC policies", available, default=available, format_func=lambda p: POLICIES[p][0]
        )

        def level(name: str, role: str, size_ways: str) -> str:
            size, ways = size_ways.split(":")
            kb = int(size[:-1]) * (1024 if size.endswith("M") else 1)
            return f"{name}:{size}:{ways}:{latency(role, kb, int(ways))}"  # DSE latency model

        levels = [level("L1", "L1", l1)]
        if l2 != "none":
            levels.append(level("L2", "L2", l2))
        levels.append(level(f"L{len(levels) + 1}", "LLC", llc))
        spec = ",".join(levels)
        st.caption(f"Hierarchy `{spec}` (name:size:ways:latency), 64-byte lines, 200-cycle memory")
        if policies:
            df = simulate(workload, spec, inclusive, tuple(policies))
            df["name"] = df["policy"].map(lambda p: POLICIES[p][0])
            colors = alt.Scale(
                domain=[POLICIES[p][0] for p in policies], range=[POLICIES[p][1] for p in policies]
            )
            a, b = st.columns(2)
            for col, metric, title in (
                (a, "llc_hit_rate", "LLC hit rate"),
                (b, "amat", "AMAT (cycles)"),
            ):
                chart = (
                    alt.Chart(df)
                    .mark_bar(cornerRadiusEnd=4, size=22)
                    .encode(
                        y=alt.Y("name:N", sort=[POLICIES[p][0] for p in policies], title=None),
                        x=alt.X(f"{metric}:Q", title=title),
                        color=alt.Color("name:N", scale=colors, legend=None),
                        tooltip=["name", alt.Tooltip(f"{metric}:Q", format=".3f")],
                    )
                )
                col.altair_chart(chart, use_container_width=True)
            cols = ["name", "llc_hit_rate", "llc_mpki", "amat", "llc_accesses"]
            st.dataframe(df[cols].rename(columns={"name": "policy"}), hide_index=True)

with tab_dse:
    cfg_file, front_file = paths.RESULTS / "dse_configs.csv", paths.RESULTS / "dse_pareto.csv"
    if not cfg_file.exists():
        st.info("Run `make explore` to generate the design-space results.")
    else:
        summ = json.loads((paths.RESULTS / "dse_summary.json").read_text())
        cfg = pd.read_csv(cfg_file)
        front = pd.read_csv(front_file)
        budget = st.slider(
            "Area budget (KB-equivalent)",
            float(cfg["area_kb"].min()),
            float(cfg["area_kb"].max()),
            float(summ["area_budget_kb"]),
        )
        pols = st.multiselect(
            "Policies",
            list(POLICIES)[:4],
            default=list(POLICIES)[:4],
            format_func=lambda p: POLICIES[p][0],
        )
        sub = cfg[cfg["policy"].isin(pols)]
        inside = sub[sub["area_kb"] <= budget]
        if len(inside):
            best = inside.loc[inside["amat"].idxmin()]
            m1, m2, m3 = st.columns(3)
            m1.metric("Best config within budget", best["config"])
            m2.metric("Its AMAT (cycles)", f"{best['amat']:.2f}")
            m3.metric("Its area (KB-eq)", f"{best['area_kb']:.0f}")
        sub = sub.assign(
            name=sub["policy"].map(lambda p: POLICIES[p][0]), within=sub["area_kb"] <= budget
        )
        colors = alt.Scale(
            domain=[POLICIES[p][0] for p in pols], range=[POLICIES[p][1] for p in pols]
        )
        dots = (
            alt.Chart(sub)
            .mark_circle(size=40, opacity=0.7)
            .encode(
                x=alt.X("area_kb:Q", scale=alt.Scale(type="log"), title="Area (KB-eq, log)"),
                y=alt.Y("amat:Q", title="Mean AMAT on held-out workloads (cycles)"),
                color=alt.Color("name:N", scale=colors, title="LLC policy"),
                tooltip=[
                    "config",
                    alt.Tooltip("area_kb:Q", format=".0f"),
                    alt.Tooltip("amat:Q", format=".2f"),
                ],
            )
        )
        true_front = front[front["method"] == "exhaustive"].sort_values("area_kb")
        line = (
            alt.Chart(true_front)
            .mark_line(interpolate="step-after", color="#191919")
            .encode(x="area_kb:Q", y="amat:Q")
        )
        rule = (
            alt.Chart(pd.DataFrame({"x": [budget]}))
            .mark_rule(strokeDash=[6, 4], color="#666666")
            .encode(x="x:Q")
        )
        st.altair_chart(dots + line + rule, use_container_width=True)
        st.caption(
            "Black step line: true Pareto front under the default-hierarchy budget. "
            "Dashed: the budget you selected."
        )
        s = summ["surrogate"]
        st.write(
            f"Surrogate on {s['test_configs']:,} unseen configs: MAPE {s['mape_pct']:.2f}%, "
            f"R² {s['r2']:.3f}, {s['speedup']:,.0f}x faster than the simulator."
        )

with tab_res:
    f = paths.RESULTS / "gap_closed.csv"
    if not f.exists():
        st.info("Run `make all` to generate results.")
    else:
        head = json.loads((paths.RESULTS / "headline.json").read_text())
        gaps = pd.read_csv(f)
        test = gaps[gaps["scope"].isin([*exp.test, "ALL_TEST"])]
        keep = ["srrip", "hawkeye", f"learned:{head['chosen_variant']}"]
        table = test[test["policy"].isin(keep)].pivot(
            index="scope", columns="policy", values="gap_closed_pct"
        )
        st.subheader("% of the LRU-to-Belady gap closed on held-out workloads")
        st.dataframe(table.round(1))
        st.caption(
            f"Learned variant: {head['chosen_variant']} ({head['predictor_kb']:.2f} KB of "
            "weights), selected on validation workloads."
        )
        for fig in ("gap_closed.png", "model_size_vs_hit_rate.png"):
            if (paths.FIGURES / fig).exists():
                st.image(str(paths.FIGURES / fig))
