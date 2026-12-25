"""Local dashboard. Start it with `ids dashboard`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from intrusion_detection import adapt, data

DATA_DIR = Path(os.environ.get("IDS_DATA_DIR", "data"))
MODELS_DIR = Path(os.environ.get("IDS_MODELS_DIR", "models"))
REPORTS_DIR = Path(os.environ.get("IDS_REPORTS_DIR", "reports"))

BUDGETS = [0.005, 0.01, 0.02, 0.05, 0.1]
FAMILY_NAMES = {
    "dos": "Denial of service", "probe": "Probing",
    "r2l": "Remote to local", "u2r": "User to root",
}
DETECTED_BY = {"classifier": "Known pattern", "anomaly": "Unusual traffic"}
METHOD_NAMES = {
    "gradient_boosting (previous)": "Gradient boosting",
    "random_forest, calibrated": "Random forest, calibrated",
    "hybrid": "Hybrid",
}
# Both are readable on the light and the dark theme.
BAR_COLOR = "#257de0"
VALUE_COLOR = "#787878"
CHART_WIDTH = 380
DETECTOR_COLORS = ["#257de0", "#f47230"]
FEATURE_NAMES = {
    "duration": "Duration (seconds)", "src_bytes": "Bytes sent", "dst_bytes": "Bytes received",
    "land": "Same source and destination", "wrong_fragment": "Bad fragments",
    "urgent": "Urgent packets", "hot": "Sensitive actions",
    "num_failed_logins": "Failed logins", "logged_in": "Logged in",
    "num_compromised": "Compromised conditions", "root_shell": "Root shell obtained",
    "su_attempted": "Tried to become root", "num_root": "Root accesses",
    "num_file_creations": "Files created", "num_shells": "Shells opened",
    "num_access_files": "Access control file operations",
    "num_outbound_cmds": "Outbound FTP commands", "is_host_login": "Host login",
    "is_guest_login": "Guest login", "count": "Recent connections, same host",
    "srv_count": "Recent connections, same service", "serror_rate": "SYN errors, same host",
    "srv_serror_rate": "SYN errors, same service", "rerror_rate": "Rejections, same host",
    "srv_rerror_rate": "Rejections, same service", "same_srv_rate": "Share to same service",
    "diff_srv_rate": "Share to different services",
    "srv_diff_host_rate": "Share to different hosts",
    "dst_host_count": "Destination: connections",
    "dst_host_srv_count": "Destination: connections, same service",
    "dst_host_same_srv_rate": "Destination: share to same service",
    "dst_host_diff_srv_rate": "Destination: share to different services",
    "dst_host_same_src_port_rate": "Destination: share from same source port",
    "dst_host_srv_diff_host_rate": "Destination: share from different hosts",
    "dst_host_serror_rate": "Destination: SYN errors",
    "dst_host_srv_serror_rate": "Destination: SYN errors, same service",
    "dst_host_rerror_rate": "Destination: rejections",
    "dst_host_srv_rerror_rate": "Destination: rejections, same service",
}


ALGORITHM_NAMES = {
    "logistic_regression": "Logistic regression", "naive_bayes": "Naive Bayes",
    "knn": "K-nearest neighbours", "decision_tree": "Decision tree",
    "random_forest": "Random forest", "gradient_boosting": "Gradient boosting",
}


@st.cache_resource(show_spinner="Loading the detector")
def load_detector(path: str, modified: float):
    # Only ever opens the model in the local models folder. joblib files can run
    # code when loaded, so the dashboard must not accept uploaded models.
    return joblib.load(path)["pipeline"]


@st.cache_data(show_spinner="Scoring traffic", max_entries=4)
def score(_detector, model_version: str, source, source_id: str):
    traffic = data.load(source)
    return traffic, _detector.rarity(traffic[data.FEATURES])


@st.cache_data
def read_report(path: str, modified: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bar_chart(frame: pd.DataFrame, label: str, value: str, percent: bool = False):
    """Horizontal bars, one colour, value at the tip and in the tooltip."""
    number = ".0%" if percent else ",d"
    base = alt.Chart(frame).encode(
        # An explicit order, because sort=None keeps the old one when data changes.
        y=alt.Y(f"{label}:N", sort=frame[label].tolist(), title=None),
        x=alt.X(
            f"{value}:Q", title=None,
            scale=alt.Scale(domain=[0, 1]) if percent else alt.Scale(nice=True),
            axis=alt.Axis(format=number, tickCount=4),
        ),
        tooltip=[alt.Tooltip(f"{label}:N"),
                 alt.Tooltip(f"{value}:Q", format=".1%" if percent else ",d")],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4, color=BAR_COLOR)
    text = base.mark_text(align="left", dx=6, color=VALUE_COLOR, fontSize=13).encode(
        text=alt.Text(f"{value}:Q", format=number)
    )
    chart = (bars + text).properties(height=34 * len(frame) + 30, padding={"right": 44})
    # Streamlit's own chart theme follows the page between light and dark.
    st.altair_chart(chart.configure_axisY(labelLimit=220), width="stretch")


def choose_source():
    """Return the traffic to analyse and an identifier for caching."""
    # Once a sample is set aside for adapting, never score on those records.
    test_file = DATA_DIR / adapt.NETWORK_FILE
    reduced = test_file.exists()
    if not reduced:
        test_file = DATA_DIR / data.TEST_FILE
    options = ["Upload a file"]
    if test_file.exists():
        options.insert(0, "NSL-KDD test file")
    choice = st.sidebar.radio("Traffic source", options)
    if choice != "Upload a file":
        if reduced:
            st.sidebar.caption(
                f"Leaves out the {adapt.SAMPLE_SIZE:,} normal records set aside for adapting."
            )
        return test_file, f"{test_file}:{test_file.stat().st_mtime}"
    upload = st.sidebar.file_uploader(
        "Traffic file", type=["csv", "txt"],
        help="No header row, with columns in NSL-KDD order. Label columns are optional.",
    )
    return (upload, upload.file_id) if upload else (None, "")


def show_traffic(detector, model_version: str) -> None:
    source, source_id = choose_source()
    if source is None:
        st.info("Upload a traffic file in the sidebar to see its alerts.")
        return
    try:
        traffic, rarity = score(detector, model_version, source, source_id)
    except ValueError as error:
        st.error(f"This file can't be read. {error}")
        return

    protocol_col, service_col, budget_col = st.columns(3)
    protocols = protocol_col.multiselect(
        "Protocol", sorted(traffic["protocol_type"].unique()), placeholder="All protocols"
    )
    services = service_col.multiselect(
        "Service", sorted(traffic["service"].unique()), placeholder="All services"
    )
    budget = budget_col.select_slider(
        "False alarm budget", sorted({*BUDGETS, detector.budget}), value=detector.budget,
        format_func="{:.1%}".format,
        help="Share of normal training traffic the detector may flag. "
             "Raising it catches more attacks and raises more false alarms.",
    )

    result = traffic.join(detector.explain_rarity(rarity, budget))
    keep = pd.Series(True, index=result.index)
    if protocols:
        keep &= result["protocol_type"].isin(protocols)
    if services:
        keep &= result["service"].isin(services)
    result = result[keep]
    if result.empty:
        st.info("No connections match these filters.")
        return

    alerts = result[result["prediction"] == "attack"].sort_values(
        "suspicion", ascending=False, kind="stable"
    )
    labelled = "label" in result and result["label"].isin(data.FAMILY_OF).all()
    show_summary(result, alerts, labelled)
    if alerts.empty:
        st.success("No alerts in this traffic.", icon=":material/check_circle:")
    else:
        show_alerts(detector, alerts, labelled)


def show_summary(result: pd.DataFrame, alerts: pd.DataFrame, labelled: bool) -> None:
    flagged = result["prediction"] == "attack"
    columns = st.columns(4 if labelled else 3)
    columns[0].metric("Connections", f"{len(result):,}")
    columns[1].metric("Alerts", f"{len(alerts):,}")
    if not labelled:
        columns[2].metric("Share flagged", f"{flagged.mean():.1%}")
    else:
        attack = result["label"] != "normal"
        columns[2].metric(
            "Attacks caught", f"{flagged[attack].mean():.1%}" if attack.any() else "No attacks"
        )
        columns[3].metric(
            "False alarms",
            f"{flagged[~attack].mean():.1%}" if (~attack).any() else "No normal traffic",
        )
    if alerts.empty:
        return

    # Side by side when there is room, stacked when there is not.
    charts = st.container(horizontal=True, gap="medium")
    with charts.container(width=CHART_WIDTH):
        st.subheader("Alerts by service")
        counts = alerts["service"].value_counts()
        frame = counts.head(8).rename_axis("Service").reset_index(name="Alerts")
        bar_chart(frame, "Service", "Alerts")
        if len(counts) > 8:
            st.caption(f"Top 8 of {len(counts)} services with alerts.")
    with charts.container(width=CHART_WIDTH):
        attacks = result[result["label"] != "normal"] if labelled else result.head(0)
        if len(attacks):
            st.subheader("Attacks caught by type")
            caught = (attacks["prediction"] == "attack").groupby(
                attacks["label"].map(data.FAMILY_OF)
            ).mean()
            present = [f for f in FAMILY_NAMES if f in caught]
            bar_chart(pd.DataFrame({
                "Attack type": [FAMILY_NAMES[f] for f in present],
                "Caught": [caught[f] for f in present],
            }), "Attack type", "Caught", percent=True)
            st.caption("Uses the labels in this file. Real traffic would not have them.")
        else:
            st.subheader("What raised the alerts")
            counts = alerts["detected_by"].map(DETECTED_BY).value_counts()
            bar_chart(
                counts.rename_axis("Detected by").reset_index(name="Alerts"),
                "Detected by", "Alerts",
            )


def show_alerts(detector, alerts: pd.DataFrame, labelled: bool) -> None:
    st.subheader("Alerts")
    table = pd.DataFrame({
        "Row": alerts.index + 1,
        "Protocol": alerts["protocol_type"],
        "Service": alerts["service"],
        "Status": alerts["flag"],
        "Bytes sent": alerts["src_bytes"].astype(int),
        "Bytes received": alerts["dst_bytes"].astype(int),
        "Suspicion": alerts["suspicion"],
        "Detected by": alerts["detected_by"].map(DETECTED_BY),
    })
    if labelled:
        table["Actual label"] = alerts["label"]
    selection = st.dataframe(
        table, hide_index=True, height=390, width="stretch",
        on_select="rerun", selection_mode="single-row",
        column_config={"Suspicion": st.column_config.NumberColumn(
            format="percent", help="Share of normal training traffic that looks less suspicious.",
        )},
    )
    st.download_button(
        "Download alerts", table.to_csv(index=False), "alerts.csv", "text/csv", on_click="ignore"
    )

    chosen = selection.selection.rows
    # A selection can outlive a filter change that shortens the table.
    position = chosen[0] if chosen and chosen[0] < len(alerts) else 0
    st.subheader(f"How row {alerts.index[position] + 1} differs from normal traffic")
    unusual = detector.unusual_features(alerts.iloc[[position]][data.FEATURES])
    st.dataframe(
        pd.DataFrame({
            "Feature": unusual["feature"].map(FEATURE_NAMES),
            "This connection": unusual["value"],
            "Typical normal value": unusual["normal_average"],
            "Standard deviations away": unusual["deviations"],
        }),
        hide_index=True, width="stretch",
        column_config={
            "This connection": st.column_config.NumberColumn(format="%.2f"),
            "Typical normal value": st.column_config.NumberColumn(format="%.2f"),
            "Standard deviations away": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        "Select a row in the alerts table to inspect it. This shows what is unusual about "
        "the connection, which is not always the exact reason it was flagged."
    )


def show_results() -> None:
    paths = {name: REPORTS_DIR / f"{name}.json" for name in ("hybrid", "binary", "adapted")}
    reports = {
        name: read_report(str(path), path.stat().st_mtime)
        for name, path in paths.items() if path.exists()
    }
    if "hybrid" not in reports:
        st.info("No results yet. Run `ids train-hybrid` to create them.")
        return
    hybrid = reports["hybrid"]
    validation = hybrid["hidden_attack_validation"]
    chosen = hybrid["test"][str(hybrid["budget"])]

    st.subheader("Catching attacks the model never trained on")
    bar_chart(pd.DataFrame({
        "Method": [METHOD_NAMES.get(name, name) for name in validation],
        "Caught": [row["hidden_types_detected"] for row in validation.values()],
    }), "Method", "Caught", percent=True)
    st.caption(
        "Average share caught per attack type, when that type is hidden from training. "
        "Uses the training file only."
    )

    st.subheader("Scores on the test file")
    rows = {"Hybrid": chosen}
    if "binary" in reports:
        rows |= {ALGORITHM_NAMES[n]: r["test"] for n, r in reports["binary"]["results"].items()}
    columns = {
        "Accuracy": lambda r: r["accuracy"],
        "Attacks caught": lambda r: r["detection_rate"],
        "New attack types caught": lambda r: r["novel_attacks"]["detection_rate"],
        "False alarms": lambda r: r["false_alarm_rate"],
    }
    percent = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(
        pd.DataFrame([{"Model": m, **{c: 100 * get(r) for c, get in columns.items()}}
                      for m, r in rows.items()]),
        hide_index=True, width="stretch", column_config=dict.fromkeys(columns, percent),
    )
    st.caption(
        f"The hybrid is set to flag {hybrid['budget']:.0%} of normal traffic, but flagged "
        f"{chosen['false_alarm_rate']:.1%} here because normal traffic in the test file "
        "differs from the training file."
    )

    if "adapted" in reports:
        show_adaptation(reports["adapted"])

    st.subheader("Hybrid detection by attack")
    by_label = {k: v for k, v in chosen["flagged_by_label"].items() if k != "normal"}
    st.dataframe(
        pd.DataFrame({
            "Attack": list(by_label),
            "Type": [FAMILY_NAMES[data.FAMILY_OF[name]] for name in by_label],
            "Caught": [100 * rate for rate in by_label.values()],
        }).sort_values("Caught"),
        hide_index=True, width="stretch",
        column_config={"Caught": st.column_config.ProgressColumn(
            format="%.0f%%", min_value=0, max_value=100
        )},
    )


def show_adaptation(report: dict) -> None:
    st.subheader("Adapting to a new network")
    rows = pd.DataFrame([
        {"Detector": name.capitalize(), "Budget": level,
         "False alarms": row["mean"][f"false_alarms@{level}"],
         "Attacks caught": row["mean"][f"detected@{level}"]}
        for name, row in report["test"].items() for level in adapt.COMPARED_BUDGETS
    ])
    base = alt.Chart(rows).encode(
        x=alt.X("False alarms:Q", axis=alt.Axis(format=".0%", tickCount=6)),
        y=alt.Y("Attacks caught:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", tickCount=5)),
        color=alt.Color(
            "Detector:N", legend=alt.Legend(orient="top", title=None),
            scale=alt.Scale(domain=["Standard", "Adapted"], range=DETECTOR_COLORS),
        ),
        tooltip=["Detector:N", alt.Tooltip("Budget:Q", format=".2%"),
                 alt.Tooltip("False alarms:Q", format=".1%"),
                 alt.Tooltip("Attacks caught:Q", format=".1%")],
    )
    chart = base.mark_line(strokeWidth=2) + base.mark_circle(size=90, opacity=1)
    st.altair_chart(chart.properties(height=320), width="stretch")
    st.caption(
        "Each point is one false alarm budget. Higher and further left is better. The adapted "
        f"detector also learned from {report['sample_size']:,} normal test records, which are "
        f"left out of both scores. Average of {report['splits']} random samples."
    )
    table = rows.pivot(index="Budget", columns="Detector",
                       values=["False alarms", "Attacks caught"])
    percent = st.column_config.NumberColumn(format="%.1f%%")
    shown = pd.DataFrame({"Budget": [f"{level:.2%}" for level in table.index]})
    for name in ("Standard", "Adapted"):
        shown[f"{name}: false alarms"] = 100 * table["False alarms", name].to_numpy()
        shown[f"{name}: caught"] = 100 * table["Attacks caught", name].to_numpy()
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config=dict.fromkeys(shown.columns[1:], percent))


def choose_detector() -> Path | None:
    """Pick between the standard and adapted detectors, when both exist."""
    paths = {
        "Standard": MODELS_DIR / "hybrid.joblib", "Adapted": MODELS_DIR / "adapted.joblib",
    }
    available = [name for name, path in paths.items() if path.exists()]
    if not available:
        return None
    if len(available) == 1:
        return paths[available[0]]
    return paths[st.sidebar.radio(
        "Detector", available,
        help="The adapted detector was fitted to a sample of normal traffic with `ids adapt`.",
    )]


def main() -> None:
    st.set_page_config(
        page_title="Intrusion detection", page_icon=":material/shield:", layout="wide"
    )
    st.title("Intrusion detection")
    model_path = choose_detector()
    traffic_tab, results_tab = st.tabs(["Traffic", "Model results"])
    with traffic_tab:
        if model_path:
            modified = model_path.stat().st_mtime
            show_traffic(
                load_detector(str(model_path), modified), f"{model_path.name}:{modified}"
            )
        else:
            st.info("No trained detector yet. Run `ids download`, then `ids train-hybrid`.")
    with results_tab:
        show_results()


main()
