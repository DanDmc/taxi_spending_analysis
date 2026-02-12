import pandas as pd
import streamlit as st
import altair as alt


st.set_page_config(page_title="Taxi Claims Dashboard", layout="wide")


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # enforce datetime
    df["trip_start_dt"] = pd.to_datetime(df["trip_start_dt"], errors="coerce", dayfirst=True)
    df["trip_end_dt"] = pd.to_datetime(df["trip_end_dt"], errors="coerce", dayfirst=True)

    # ensure numeric
    df["total_cost"] = pd.to_numeric(df["total_cost"], errors="coerce")

    return df


df = load_data("data_processed/trips_clean.csv")

# Sidebar (ONLY month + outliers)
st.sidebar.header("Filters")

include_outliers = st.sidebar.checkbox("Include outliers*", value=True)
st.sidebar.caption("*>=95th percentile of individual trip cost")

df_base = df[df["is_valid_trip"]].copy()
if not include_outliers and "is_outlier" in df_base.columns:
    df_base = df_base[~df_base["is_outlier"]].copy()

# time features
df_base["month"] = df_base["trip_start_dt"].dt.to_period("m").astype(str)
df_base["weekday"] = df_base["trip_start_dt"].dt.day_name()
df_base["hour"] = df_base["trip_start_dt"].dt.hour

months = sorted(df_base["month"].dropna().unique().tolist())
selected_months = st.sidebar.multiselect("Months", months, default=months)

df_a = df_base[df_base["month"].isin(selected_months)].copy()

# ----------------------------
# Page layout
# ----------------------------
st.title("Taxi Claims Dashboard")
st.caption(
    "View of taxi ride volume and cost patterns, with breakdowns by division, card number, routes, weekday, and trip start hour."
)

# Tabs (keep them explicit so it's obvious where each breakdown lives)
tab_overview, tab_div, tab_card, tab_route, tab_weekday, tab_hour = st.tabs(
    ["Overview", "By Division", "By Card Number", "By Routes", "By Weekday", "By Trip Start Hour"]
)

# ----------------------------
# Overview tab
# ----------------------------
with tab_overview:
    st.subheader("Overview")

    # Quick headline KPIs for the currently filtered months
    start_dt = df_a["trip_start_dt"].min()
    end_dt = df_a["trip_start_dt"].max()

    rides = len(df_a)
    cost = df_a["total_cost"].sum(skipna=True)

    # "Average per month" = totals divided by number of months in view
    n_months = df_a["month"].nunique() if "month" in df_a.columns else 0
    avg_rides = (rides / n_months) if n_months > 0 else None
    avg_monthly_cost = (cost / n_months) if n_months > 0 else None

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Date range",
        f"{start_dt.date()} → {end_dt.date()}" if pd.notna(start_dt) and pd.notna(end_dt) else "N/A",
    )
    c2.metric("Total rides", f"{rides:,}")
    c3.metric("Total cost", f"{cost:,.2f}")
    c4.metric("Avg rides / month", f"{avg_rides:,.1f}" if avg_rides is not None else "N/A")
    c5.metric("Avg cost / month", f"{avg_monthly_cost:,.2f}" if avg_monthly_cost is not None else "N/A")

    st.divider()
    
    # Summary Individual Ride stats (overall) 
    st.markdown("### Individual Trip Stats (Overall)")

    stats_cols = ["total_cost", "duration_min", "distance_km"]
    stats_cols = [c for c in stats_cols if c in df_a.columns]

    overall_stats = (
        df_a[stats_cols]
        .apply(pd.to_numeric, errors="coerce")
        .describe(percentiles=[0.25, 0.5, 0.75])
        .loc[["mean", "25%", "50%", "75%"]]
        .T
        .reset_index()
        .rename(columns={"index": "metric"})
    )

    st.dataframe(overall_stats, use_container_width=True)

    st.divider()

    # Build datatable for monthly summary

    monthly_summary = (
        df_a.groupby("month")
        .agg(
            num_rides=("total_cost", "count"),
            taxi_fare=("taxi_fare", "sum"),
            admin_fee=("admin_fee", "sum"),
            total_cost=("total_cost", "sum"),
            avg_cost=("total_cost", "mean"),
            avg_duration_min=("duration_min", "mean"),
            avg_distance_km=("distance_km", "mean"),
        )
        .reset_index()
        .sort_values("month")
    )

    # display trend visualization by month
    st.markdown("### Trends by month")

    st.markdown("**Total cost by month**")
    st.line_chart(monthly_summary.set_index("month")[["total_cost"]], height=320)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Ride volume by month**")
        st.line_chart(monthly_summary.set_index("month")[["num_rides"]], height=180)

    with col_right:
        st.markdown("**Average cost per ride by month**")
        st.line_chart(monthly_summary.set_index("month")[["avg_cost"]], height=180)

    # Monthly rollups — shows whether spend is trending up, and whether it's rides vs $/ride
    st.markdown("### Monthly summary")

    st.dataframe(monthly_summary, use_container_width=True)

    st.divider()

    # Quartiles by month — helps spot shifts in the "typical" trip, not just totals
    st.markdown("### Monthly quartiles (cost, duration, distance)")

    monthly_quartiles = (
        df_a.groupby("month")[stats_cols]
        .apply(lambda g: g.apply(pd.to_numeric, errors="coerce").quantile([0.25, 0.5, 0.75]).T)
        .reset_index()
        .rename(columns={"level_1": "metric", 0.25: "p25", 0.5: "p50", 0.75: "p75"})
    )

    monthly_means = (
        df_a.groupby("month")[stats_cols]
        .mean(numeric_only=True)
        .reset_index()
        .melt(id_vars="month", var_name="metric", value_name="mean")
    )

    monthly_stats = monthly_quartiles.merge(monthly_means, on=["month", "metric"], how="left")
    st.dataframe(monthly_stats.sort_values(["month", "metric"]), use_container_width=True)

    st.divider()

# ----------------------------
# Breakdown Tabs
# ----------------------------

#by Division
with tab_div:
    st.subheader("By Division")

    if "division_code" not in df_a.columns:
        st.info("No division_code column found in this dataset.")
    else:
        # keep missing divisions visible (otherwise groupby drops them)
        df_div = df_a.copy()
        df_div["division_code"] = df_div["division_code"].fillna("unknown")

        # roll up by division: total cost, ride count, avg cost/ride
        division_summary = (
            df_div.groupby("division_code", dropna=False)
            .agg(
                total_cost=("total_cost", "sum"),
                num_rides=("total_cost", "count"),
                avg_cost=("total_cost", "mean"),
            )
            .reset_index()
            .sort_values("total_cost", ascending=False)
        )

        # add cost share + ride share (simple but very useful)
        total_cost_all = division_summary["total_cost"].sum()
        total_rides_all = division_summary["num_rides"].sum()

        division_summary["cost_share_pct"] = (
            (division_summary["total_cost"] / total_cost_all * 100).round(2)
            if total_cost_all > 0
            else 0.0
        )
        division_summary["ride_share_pct"] = (
            (division_summary["num_rides"] / total_rides_all * 100).round(2)
            if total_rides_all > 0
            else 0.0
        )

        st.markdown("### Top divisions by total cost")

        top_n = st.slider("Show top N divisions", 5, 30, 10)

        top_div = (
            division_summary
            .sort_values("total_cost", ascending=False)
            .head(top_n)
            .copy()
        )

        # force left→right order (highest→lowest) using Altair
        order = top_div["division_code"].tolist()

        chart = (
            alt.Chart(top_div)
            .mark_bar()
            .encode(
                x=alt.X("division_code:N", sort=order, title="division"),
                y=alt.Y("total_cost:Q", title="total cost"),
                tooltip=[
                    alt.Tooltip("division_code:N", title="division"),
                    alt.Tooltip("total_cost:Q", title="total cost", format=",.2f"),
                    alt.Tooltip("num_rides:Q", title="rides", format=",.0f"),
                    alt.Tooltip("avg_cost:Q", title="avg cost/ride", format=",.2f"),
                    alt.Tooltip("cost_share_pct:Q", title="cost share (%)", format=".2f"),
                    alt.Tooltip("ride_share_pct:Q", title="ride share (%)", format=".2f"),
                ],
            )
            .properties(height=320)
        )

        st.altair_chart(chart, use_container_width=True)

        st.divider()

        st.markdown("### Division summary (cost + ride share)")
        st.dataframe(division_summary, use_container_width=True)

# By Card Number

with tab_card:
    st.subheader("By Card Number")

    if "card_no" not in df_a.columns:
        st.info("No card_no column found in this dataset.")
    else:
        df_card = df_a.copy()
        df_card["card_no"] = df_card["card_no"].fillna("unknown")

        # roll up by card: rides, spend, avg cost/ride
        card_summary = (
            df_card.groupby("card_no", dropna=False)
            .agg(
                num_rides=("total_cost", "count"),
                total_cost=("total_cost", "sum"),
                avg_cost=("total_cost", "mean"),
            )
            .reset_index()
            .sort_values("total_cost", ascending=False)
        )

        # headline stat: how many cards are active in the selected months
        num_unique_cards = card_summary["card_no"].nunique()
        st.metric("Unique cards", f"{num_unique_cards:,}")

        st.divider()

        # ---- concentration: how much top X% cards contribute ----
        st.markdown("### Concentration (top cards by total spend)")

        total_rides = card_summary["num_rides"].sum()
        total_spend = card_summary["total_cost"].sum()
        n_cards = len(card_summary)

        # rank percent (1..n) / n
        card_summary = card_summary.reset_index(drop=True)
        card_summary["card_pct"] = (card_summary.index + 1) / n_cards

        def top_x_table(df_in: pd.DataFrame, x_list=(5, 10, 20)) -> pd.DataFrame:
            rows = []
            for x in x_list:
                cutoff = x / 100
                subset = df_in[df_in["card_pct"] <= cutoff]

                rides_total = subset["num_rides"].sum()
                spend_total = subset["total_cost"].sum()

                rides_share = (rides_total / total_rides * 100) if total_rides > 0 else 0.0
                spend_share = (spend_total / total_spend * 100) if total_spend > 0 else 0.0

                rows.append({
                    "top % of cards (by total spend)": f"{x}%",
                    "number of cards": len(subset),
                    "total rides": int(rides_total),
                    "total spend": round(spend_total, 2),
                    "% of rides": round(rides_share, 1),
                    "% of spend": round(spend_share, 1),
                })
            return pd.DataFrame(rows)

        st.dataframe(top_x_table(card_summary), use_container_width=True)

        st.divider()

        # ---- distributions 
        st.markdown("### Distributions of ride and spend by card")

        # use only valid numeric values
        dist_df = card_summary.copy()
        dist_df["num_rides"] = pd.to_numeric(dist_df["num_rides"], errors="coerce")
        dist_df["total_cost"] = pd.to_numeric(dist_df["total_cost"], errors="coerce")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Distribution of rides per card**")

            rides_hist = (
                alt.Chart(dist_df.dropna(subset=["num_rides"]))
                .mark_bar()
                .encode(
                    x=alt.X("num_rides:Q", bin=alt.Bin(maxbins=30), title="number of rides (per card)"),
                    y=alt.Y("count():Q", title="number of cards"),
                    tooltip=[alt.Tooltip("count():Q", title="cards")],
                )
                .properties(height=240)
            )
            st.altair_chart(rides_hist, use_container_width=True)

        with col2:
            st.markdown("**Distribution of total spend per card**")

            spend_hist = (
                alt.Chart(dist_df.dropna(subset=["total_cost"]))
                .mark_bar()
                .encode(
                    x=alt.X("total_cost:Q", bin=alt.Bin(maxbins=30), title="total spend (per card)"),
                    y=alt.Y("count():Q", title="number of cards"),
                    tooltip=[alt.Tooltip("count():Q", title="cards")],
                )
                .properties(height=240)
            )
            st.altair_chart(spend_hist, use_container_width=True)
        
        # ---- table: top cards
        st.markdown("### Top cards by total spend")

        top_n_cards = st.slider("Show top N cards", 5, 50, 20)
        st.dataframe(card_summary.head(top_n_cards), use_container_width=True)

# ----------------------------
# By Routes
# ----------------------------
with tab_route:
    st.subheader("By Routes")

    needed = {"pickup_postal", "destination_postal"}
    if not needed.issubset(df_a.columns):
        st.info("pickup_postal / destination_postal columns not found in this dataset.")
    else:
        # only keep rows with both ends present
        route_df = df_a[df_a["pickup_postal"].notna() & df_a["destination_postal"].notna()].copy()

        if route_df.empty:
            st.info("No valid routes found (missing pickup/destination postal codes).")
        else:
            # make sure postals are clean for display/grouping
            route_df["pickup_postal"] = pd.to_numeric(route_df["pickup_postal"], errors="coerce")
            route_df["destination_postal"] = pd.to_numeric(route_df["destination_postal"], errors="coerce")
            route_df = route_df.dropna(subset=["pickup_postal", "destination_postal"]).copy()

            # roll up routes
            route_summary = (
                route_df.groupby(["pickup_postal", "destination_postal"])
                .agg(
                    num_rides=("total_cost", "count"),
                    total_cost=("total_cost", "sum"),
                    avg_cost=("total_cost", "mean"),
                )
                .reset_index()
            )

            # shares (within currently filtered months)
            total_rides = route_summary["num_rides"].sum()
            total_spend = route_summary["total_cost"].sum()

            route_summary["ride_share_pct"] = (
                (route_summary["num_rides"] / total_rides * 100).round(2) if total_rides > 0 else 0.0
            )
            route_summary["cost_share_pct"] = (
                (route_summary["total_cost"] / total_spend * 100).round(2) if total_spend > 0 else 0.0
            )

            # for display + selection
            route_summary["route_label"] = (
                route_summary["pickup_postal"].astype(int).astype(str)
                + " → "
                + route_summary["destination_postal"].astype(int).astype(str)
            )

            # ---- Top routes table ----
            st.markdown("### Top routes")

            rank_by = st.selectbox("Rank routes by", ["total_cost", "num_rides"], index=0)

            route_summary_sorted = route_summary.sort_values(rank_by, ascending=False).reset_index(drop=True)

            top_n = st.slider("Show top N routes", 5, 50, 10)
            top_routes = route_summary_sorted.head(top_n).copy()

            st.dataframe(
                top_routes[
                    [
                        "route_label",
                        "num_rides",
                        "ride_share_pct",
                        "total_cost",
                        "cost_share_pct",
                        "avg_cost",
                    ]
                ],
                use_container_width=True,
            )

            st.divider()

            # ---- Route drilldown ----
            st.markdown("### Selected route details")

            # default: top route by total cost (index=0 after sorting)
            default_route = route_summary_sorted.iloc[0]["route_label"]
            selected_route = st.selectbox(
                "Pick a route to inspect",
                options=route_summary_sorted["route_label"].tolist(),
                index=route_summary_sorted["route_label"].tolist().index(default_route),
            )

            # map label back to (pickup, destination)
            sel_row = route_summary_sorted[route_summary_sorted["route_label"] == selected_route].iloc[0]
            sel_pick = int(sel_row["pickup_postal"])
            sel_dest = int(sel_row["destination_postal"])

            route_specific = route_df[
                (route_df["pickup_postal"].astype(int) == sel_pick)
                & (route_df["destination_postal"].astype(int) == sel_dest)
            ].copy()

            # per-card frequency on this route (for median / max)
            if "card_no" in route_specific.columns:
                card_route_freq = (
                    route_specific.groupby("card_no")
                    .size()
                    .reset_index(name="num_rides")
                    .sort_values("num_rides", ascending=False)
                )
                median_rides_per_card = float(card_route_freq["num_rides"].median()) if not card_route_freq.empty else 0.0
                max_rides_by_single_card = int(card_route_freq["num_rides"].max()) if not card_route_freq.empty else 0
                unique_cards = int(route_specific["card_no"].nunique())
            else:
                median_rides_per_card = 0.0
                max_rides_by_single_card = 0
                unique_cards = 0

            most_common_hour = int(route_specific["hour"].mode().iloc[0]) if "hour" in route_specific.columns and not route_specific.empty else None
            most_common_weekday = (
                str(route_specific["weekday"].mode().iloc[0]) if "weekday" in route_specific.columns and not route_specific.empty else None
            )

            # quick KPI row for the selected route
            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("Route", selected_route)
            r2.metric("Total rides", f"{len(route_specific):,}")
            r3.metric("Unique cards", f"{unique_cards:,}")
            r4.metric("Median rides/card", f"{median_rides_per_card:,.0f}")
            r5.metric("Max rides (single card)", f"{max_rides_by_single_card:,}")

            st.caption(
                f"Most common start hour: {most_common_hour if most_common_hour is not None else 'N/A'} | "
                f"Most common weekday: {most_common_weekday if most_common_weekday is not None else 'N/A'}"
            )

            st.divider()

            # ---- Visuals: hour + weekday distributions for this route ----
            st.markdown("### When does this route occur?")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Trip start hour distribution (selected route)**")
                if "hour" in route_specific.columns and not route_specific.empty:
                    hour_counts = (
                        route_specific["hour"]
                        .value_counts()
                        .sort_index()
                        .rename_axis("hour")
                        .reset_index(name="rides")
                    )
                    hour_chart = (
                        alt.Chart(hour_counts)
                        .mark_bar()
                        .encode(
                            x=alt.X("hour:O", title="trip start hour"),
                            y=alt.Y("rides:Q", title="number of rides"),
                            tooltip=["hour", "rides"],
                        )
                        .properties(height=240)
                    )
                    st.altair_chart(hour_chart, use_container_width=True)
                else:
                    st.info("Hour column not available for this route.")

            with col2:
                st.markdown("**Weekday distribution (selected route)**")
                if "weekday" in route_specific.columns and not route_specific.empty:
                    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                    wd_counts = (
                        route_specific["weekday"]
                        .value_counts()
                        .reindex(weekday_order)
                        .fillna(0)
                        .rename_axis("weekday")
                        .reset_index(name="rides")
                    )
                    wd_chart = (
                        alt.Chart(wd_counts)
                        .mark_bar()
                        .encode(
                            x=alt.X("weekday:O", sort=weekday_order, title="weekday"),
                            y=alt.Y("rides:Q", title="number of rides"),
                            tooltip=["weekday", "rides"],
                        )
                        .properties(height=240)
                    )
                    st.altair_chart(wd_chart, use_container_width=True)
                else:
                    st.info("Weekday column not available for this route.")


# ----------------------------
# By Weekday
# ----------------------------
with tab_weekday:
    st.subheader("By Weekday")

    if "weekday" not in df_a.columns:
        st.info("Weekday information not available in this dataset.")
    else:
        # enforce logical weekday order
        weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        weekday_summary = (
            df_a.groupby("weekday")
            .agg(
                num_rides=("total_cost", "count"),
                total_cost=("total_cost", "sum"),
            )
            .reindex(weekday_order)
            .fillna(0)
            .reset_index()
        )

        # ---- visualisations ----
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Total rides by weekday**")
            rides_chart = (
                alt.Chart(weekday_summary)
                .mark_bar()
                .encode(
                    x=alt.X("weekday:O", sort=weekday_order, title="weekday"),
                    y=alt.Y("num_rides:Q", title="number of rides"),
                    tooltip=["weekday", "num_rides"],
                )
                .properties(height=280)
            )
            st.altair_chart(rides_chart, use_container_width=True)

        with col2:
            st.markdown("**Total cost by weekday**")
            cost_chart = (
                alt.Chart(weekday_summary)
                .mark_bar()
                .encode(
                    x=alt.X("weekday:O", sort=weekday_order, title="weekday"),
                    y=alt.Y("total_cost:Q", title="total cost"),
                    tooltip=["weekday", alt.Tooltip("total_cost:Q", format=",.2f")],
                )
                .properties(height=280)
            )
            st.altair_chart(cost_chart, use_container_width=True)

        st.divider()

        # ---- table (for exact values) ----
        st.markdown("### Weekday summary")
        st.dataframe(weekday_summary, use_container_width=True)



# ----------------------------
# By Trip Start Hour
# ----------------------------
with tab_hour:
    st.subheader("By Trip Start Hour")

    if "hour" not in df_a.columns:
        st.info("Hour information not available in this dataset.")
    else:
        # roll up by hour of day
        hourly_summary = (
            df_a.groupby("hour")
            .agg(
                total_cost=("total_cost", "sum"),
                avg_cost=("total_cost", "mean"),
                num_rides=("total_cost", "count"),
            )
            .reset_index()
            .sort_values("hour")
        )

        # totals (for % calcs)
        total_cost_all = hourly_summary["total_cost"].sum()
        total_rides_all = hourly_summary["num_rides"].sum()

        hourly_summary["total_cost_pct"] = (
            hourly_summary["total_cost"] / total_cost_all * 100 if total_cost_all > 0 else 0.0
        )
        hourly_summary["num_rides_pct"] = (
            hourly_summary["num_rides"] / total_rides_all * 100 if total_rides_all > 0 else 0.0
        )

        # ----------------------------
        # Visualisations
        # ----------------------------
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Total taxi cost by hour of day**")
            cost_chart = (
                alt.Chart(hourly_summary)
                .mark_bar()
                .encode(
                    x=alt.X("hour:O", title="hour of day", sort=list(range(24))),
                    y=alt.Y("total_cost:Q", title="total cost"),
                    tooltip=[
                        alt.Tooltip("hour:O", title="hour"),
                        alt.Tooltip("total_cost:Q", title="total cost", format=",.2f"),
                        alt.Tooltip("total_cost_pct:Q", title="% of total cost", format=".2f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(cost_chart, use_container_width=True)

        with col2:
            st.markdown("**Number of rides by hour of day**")
            rides_chart = (
                alt.Chart(hourly_summary)
                .mark_line(point=True)
                .encode(
                    x=alt.X("hour:O", title="hour of day", sort=list(range(24))),
                    y=alt.Y("num_rides:Q", title="number of rides"),
                    tooltip=[
                        alt.Tooltip("hour:O", title="hour"),
                        alt.Tooltip("num_rides:Q", title="rides", format=",.0f"),
                        alt.Tooltip("num_rides_pct:Q", title="% of rides", format=".2f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(rides_chart, use_container_width=True)

        st.divider()

        st.markdown("**Average taxi cost per ride by hour of day**")
        avg_cost_chart = (
            alt.Chart(hourly_summary)
            .mark_line(point=True)
            .encode(
                x=alt.X("hour:O", title="hour of day", sort=list(range(24))),
                y=alt.Y("avg_cost:Q", title="average cost per ride"),
                tooltip=[
                    alt.Tooltip("hour:O", title="hour"),
                    alt.Tooltip("avg_cost:Q", title="avg cost/ride", format=",.2f"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(avg_cost_chart, use_container_width=True)

        st.divider()

        # ----------------------------
        # Cost-saving scenario
        # ----------------------------
        st.markdown("### What-if: shifting trips to a different hour")

        # defaults: highest total-cost hour -> hour before it
        peak_row = hourly_summary.sort_values("total_cost", ascending=False).iloc[0]
        default_from_hour = int(peak_row["hour"])
        default_to_hour = (default_from_hour - 1) % 24

        col_from, col_to = st.columns(2)

        with col_from:
            from_hour = st.selectbox(
                "Shift trips from hour",
                options=list(range(24)),
                index=list(range(24)).index(default_from_hour),
                key="from_hour",
            )

        with col_to:
            to_hour = st.selectbox(
                "Shift trips to hour",
                options=list(range(24)),
                index=list(range(24)).index(default_to_hour),
                key="to_hour",
            )

        # fetch stats for selected hours
        from_row = hourly_summary[hourly_summary["hour"] == from_hour].iloc[0]
        to_row = hourly_summary[hourly_summary["hour"] == to_hour].iloc[0]

        num_trips_shifted = float(from_row["num_rides"])
        current_cost = float(from_row["total_cost"])
        hypothetical_cost = num_trips_shifted * float(to_row["avg_cost"])

        savings = current_cost - hypothetical_cost
        savings_pct = (savings / total_cost_all * 100) if total_cost_all > 0 else 0.0

        # monthly averages over selected months
        n_months = df_a["month"].nunique() if "month" in df_a.columns else 0
        if n_months > 0:
            avg_monthly_savings = savings / n_months
            avg_monthly_total_spend = total_cost_all / n_months
            avg_monthly_savings_pct = (
                avg_monthly_savings / avg_monthly_total_spend * 100
                if avg_monthly_total_spend > 0
                else 0.0
            )
        else:
            avg_monthly_savings = 0.0
            avg_monthly_total_spend = 0.0
            avg_monthly_savings_pct = 0.0

        s1, s2, s3 = st.columns(3)
        s1.metric("Trips shifted", f"{int(num_trips_shifted):,}")
        s2.metric("Estimated savings", f"{savings:,.2f}")
        s3.metric("% of total spend", f"{savings_pct:.2f}%")

        m1, m2 = st.columns(2)
        m1.metric("Avg monthly savings", f"{avg_monthly_savings:,.2f}")
        m2.metric("Avg monthly savings (% of monthly spend)", f"{avg_monthly_savings_pct:.2f}%")

        st.caption(
            "Assumes the same number of trips occur, but are priced at the average cost of the target hour.\n"
            "Monthly figures are averaged over the selected months."
        )

        st.divider()

        # ----------------------------
        # Table (for reference)
        # ----------------------------
        st.markdown("### Hourly summary")
        st.dataframe(hourly_summary, use_container_width=True)

