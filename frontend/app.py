
import os
import re
import json
import requests
import pandas as pd
import streamlit as st
import altair as alt

# ==========================================
# CONFIGURATION
# ==========================================

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Free Fire Player Detection",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

.main-title {
    font-size: 32px;
    font-weight: 750;
    margin-bottom: 0;
}

.subtitle {
    color: #9299A5;
    font-size: 15px;
    margin-top: 5px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: rgba(128,128,128,0.07);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.15);
}

div[data-testid="stForm"] {
    border: 1px solid rgba(128,128,128,0.2);
    padding: 24px;
    border-radius: 14px;
}

div[data-testid="stButton"] button,
div[data-testid="stFormSubmitButton"] button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.result-normal {
    background: rgba(34, 197, 94, 0.10);
    border: 1px solid rgba(34, 197, 94, 0.4);
    padding: 18px;
    border-radius: 12px;
    color: #16A34A;
    font-weight: 700;
    font-size: 20px;
    text-align: center;
}

.result-suspicious {
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(239, 68, 68, 0.4);
    padding: 18px;
    border-radius: 12px;
    color: #DC2626;
    font-weight: 700;
    font-size: 20px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# API FUNCTIONS
# ==========================================

def api_get(path, params=None):
    try:
        response = requests.get(
            f"{API_URL}{path}",
            params=params,
            timeout=10
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as exc:
        st.error(f"Backend connection error: {exc}")
        return None


def api_post(path, payload):
    try:
        response = requests.post(
            f"{API_URL}{path}",
            json=payload,
            timeout=20
        )
        response.raise_for_status()
        return response.json()

    except requests.HTTPError:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        st.error(f"Prediction failed: {detail}")
        return None

    except requests.RequestException as exc:
        st.error(f"Backend connection error: {exc}")
        return None


def api_delete(path):
    try:
        response = requests.delete(
            f"{API_URL}{path}",
            timeout=10
        )
        response.raise_for_status()
        return True

    except requests.RequestException as exc:
        st.error(f"Delete failed: {exc}")
        return False


# ==========================================
# STATISTICS EXTRACTION
# ==========================================

STAT_FIELDS = {
    "Total Matches": [
        "total_match_count",
        "Total match count",
        "total_matches",
        "matches"
    ],
    "Booyah Count": [
        "booyah_count",
        "Booyah count",
        "booyah"
    ],
    "Total Kills": [
        "total_kill_count",
        "Total kill count",
        "total_kills",
        "kills"
    ],
    "Total Eliminations": [
        "total_elimination",
        "Total elimination",
        "total_eliminations",
        "eliminations"
    ],
    "Win Rate": [
        "win_rate",
        "Win rate",
        "win_rate_percent"
    ],
    "Headshot Rate": [
        "headshot_rate",
        "Headshot rate",
        "headshot_rate_percent"
    ],
    "KD Ratio": [
        "kd_ratio",
        "Kd ratio",
        "KD Ratio",
        "kd"
    ]
}


def normalize_key(key):
    """Make different key formats comparable."""
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def find_statistics(record):
    """
    Extract player statistics from different possible
    backend response structures.
    """

    if not isinstance(record, dict):
        return {}

    possible_containers = [
        "input_data",
        "player_data",
        "player_stats",
        "statistics",
        "features",
        "input",
        "data"
    ]

    sources = [record]

    for container in possible_containers:
        value = record.get(container)

        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (ValueError, TypeError):
                continue

        if isinstance(value, dict):
            sources.insert(0, value)

    extracted = {}

    for label, possible_keys in STAT_FIELDS.items():

        matching_keys = {
            normalize_key(key)
            for key in possible_keys
        }

        found = False

        for source in sources:

            for key, value in source.items():

                if normalize_key(key) in matching_keys:

                    if value is not None:
                        extracted[label] = value
                        found = True
                        break

            if found:
                break

    return extracted


# ==========================================
# DISPLAY PLAYER DETAILS
# ==========================================

def show_record_details(record):

    if not isinstance(record, dict):
        st.error("Invalid record information received.")
        return

    # Some APIs return the record inside another object.
    for wrapper in ["record", "data"]:
        if isinstance(record.get(wrapper), dict):
            record = record[wrapper]
            break

    st.markdown("### Player Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Record ID",
        f"#{record.get('id', '-')}"
    )

    col2.metric(
        "Player Name",
        record.get("player_name", "Player")
    )

    col3.metric(
        "Player ID",
        record.get("player_id") or "Not provided"
    )

    st.caption(
        f"Prediction date: {record.get('created_at', '-')}"
    )

    st.divider()

    st.markdown("### Player Statistics")

    statistics = find_statistics(record)

    if statistics:

        # Four columns for a clean statistics layout.
        stat_items = list(STAT_FIELDS.keys())

        for start in range(0, len(stat_items), 4):

            current_items = stat_items[start:start + 4]
            columns = st.columns(4)

            for index, label in enumerate(current_items):

                value = statistics.get(label, "N/A")

                if value != "N/A":

                    if label in ["Win Rate", "Headshot Rate"]:
                        display_value = f"{value}%"
                    else:
                        display_value = str(value)

                else:
                    display_value = "N/A"

                columns[index].metric(
                    label,
                    display_value
                )

    else:

        st.warning(
            "Player statistics were not returned by the backend. "
            "Check the /history/{record_id} API response."
        )

    st.divider()

    st.markdown("### Classification Result")

    prediction = record.get("prediction", "Unknown")
    probability = record.get("model_probability")

    if prediction == "Suspicious":
        st.error("🚨 Suspicious Player")

    elif prediction == "Normal":
        st.success("✅ Normal Player")

    else:
        st.info(f"Prediction: {prediction}")

    if probability is not None:

        chart, normal_pct, suspicious_pct = show_prediction_chart(
            prediction,
            probability
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Normal Probability",
            f"{normal_pct:.2f}%"
        )

        col2.metric(
            "Suspicious Probability",
            f"{suspicious_pct:.2f}%"
        )

        st.altair_chart(
            chart,
            use_container_width=True
        )


# ==========================================
# DONUT CHART
# ==========================================

def show_prediction_chart(prediction, probability):

    if prediction == "Suspicious":
        suspicious_percentage = probability * 100
        normal_percentage = (1 - probability) * 100

    else:
        normal_percentage = probability * 100
        suspicious_percentage = (1 - probability) * 100

    chart_data = pd.DataFrame({
        "Class": ["Normal", "Suspicious"],
        "Percentage": [
            normal_percentage,
            suspicious_percentage
        ]
    })

    chart = (
        alt.Chart(chart_data)
        .mark_arc(
            innerRadius=75,
            outerRadius=115,
            cornerRadius=5
        )
        .encode(
            theta=alt.Theta(
                "Percentage:Q",
                stack=True
            ),
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(
                    domain=["Normal", "Suspicious"],
                    range=["#22C55E", "#EF4444"]
                ),
                legend=alt.Legend(
                    orient="bottom",
                    title=None
                )
            ),
            tooltip=[
                alt.Tooltip("Class:N"),
                alt.Tooltip("Percentage:Q", format=".2f")
            ]
        )
        .properties(height=300)
    )

    return chart, normal_percentage, suspicious_percentage


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🎮 Free Fire Player Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Player Classification System'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# BACKEND STATUS
# ==========================================

health = api_get("/health")

if health and health.get("model_loaded"):
    st.success("● Backend connected | Random Forest model ready")
else:
    st.warning("● Backend or model is not ready.")


# ==========================================
# NAVIGATION
# ==========================================

page = st.radio(
    "Navigation",
    [
        "📊 Dashboard",
        "🔍 New Prediction",
        "📜 Prediction History"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# ==========================================
# DASHBOARD
# ==========================================

if page == "📊 Dashboard":

    st.markdown("## Dashboard Overview")

    data = api_get(
        "/history",
        params={"limit": 500}
    )

    if data is not None:

        history = data.get("history", [])

        total = len(history)

        suspicious = sum(
            item["prediction"] == "Suspicious"
            for item in history
        )

        normal = total - suspicious

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", total)
        col2.metric("Normal Players", normal)
        col3.metric("Suspicious Players", suspicious)

        st.divider()

        if history:

            st.markdown("### Recent Predictions")

            recent_df = pd.DataFrame(history)

            columns_to_show = [
                "id",
                "created_at",
                "player_name",
                "player_id",
                "prediction"
            ]

            recent_df = recent_df[
                [c for c in columns_to_show if c in recent_df.columns]
            ].head(10)

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No predictions available yet.")


# ==========================================
# NEW PREDICTION
# ==========================================

elif page == "🔍 New Prediction":

    st.markdown("## Enter Player Statistics")

    st.caption(
        "Enter the player's statistics to classify the player."
    )

    with st.form("player_prediction_form"):

        st.markdown("#### Match Information")

        col1, col2 = st.columns(2)

        with col1:

            player_id = st.text_input(
                "Player ID (Optional)",
                placeholder="e.g. 1234"
            )

            total_match_count = st.number_input(
                "Total Match Count",
                min_value=0,
                value=None,
                step=1,
                format="%d",
                placeholder="e.g. 100"
            )

            booyah_count = st.number_input(
                "Booyah Count",
                min_value=0,
                value=None,
                step=1,
                format="%d",
                placeholder="e.g. 25"
            )

            total_kill_count = st.number_input(
                "Total Kill Count",
                min_value=0,
                value=None,
                step=1,
                format="%d",
                placeholder="e.g. 450"
            )

        with col2:

            total_elimination = st.number_input(
                "Total Elimination",
                min_value=0,
                value=None,
                step=1,
                format="%d",
                placeholder="e.g. 300"
            )

            win_rate = st.number_input(
                "Win Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
                format="%.1f",
                placeholder="e.g. 45.5"
            )

            headshot_rate = st.number_input(
                "Headshot Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
                format="%.1f",
                placeholder="e.g. 65.5"
            )

            kd_ratio = st.number_input(
                "KD Ratio",
                min_value=0.0,
                value=None,
                step=0.01,
                format="%.2f",
                placeholder="e.g. 3.25"
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Player",
            type="primary",
            use_container_width=True
        )

    if submitted:

        values = [
            total_match_count,
            booyah_count,
            total_kill_count,
            total_elimination,
            win_rate,
            headshot_rate,
            kd_ratio
        ]

        if any(value is None for value in values):

            st.error("Please fill in all seven statistics.")

        elif booyah_count > total_match_count:

            st.error(
                "Booyah count cannot exceed total match count."
            )

        else:

            payload = {
                "player_name": "Player",
                "player_id": player_id.strip() or None,
                "total_match_count": total_match_count,
                "booyah_count": booyah_count,
                "total_kill_count": total_kill_count,
                "total_elimination": total_elimination,
                "win_rate": win_rate,
                "headshot_rate": headshot_rate,
                "kd_ratio": kd_ratio
            }

            result = api_post("/predict", payload)

            if result:

                # Save exact user input for the current session.
                result["input_data"] = payload

                st.session_state["last_prediction"] = result

                st.divider()

                st.markdown("## Prediction Result")

                prediction = result["prediction"]
                probability = result.get("model_probability")

                if prediction == "Suspicious":

                    st.markdown(
                        '<div class="result-suspicious">'
                        '🚨 SUSPICIOUS PLAYER'
                        '</div>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<div class="result-normal">'
                        '✅ NORMAL PLAYER'
                        '</div>',
                        unsafe_allow_html=True
                    )

                if probability is not None:

                    chart, normal_pct, suspicious_pct = show_prediction_chart(
                        prediction,
                        probability
                    )

                    col1, col2 = st.columns([1.2, 1])

                    with col1:

                        st.markdown("### Classification Distribution")

                        st.altair_chart(
                            chart,
                            use_container_width=True
                        )

                    with col2:

                        st.markdown("### Model Probabilities")

                        st.metric("Normal", f"{normal_pct:.2f}%")
                        st.metric("Suspicious", f"{suspicious_pct:.2f}%")

                st.success(
                    f"Prediction saved! Record ID: #{result['id']}"
                )

                st.markdown("### Submitted Player Statistics")

                show_record_details(result)


# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "📜 Prediction History":

    st.markdown("## Prediction History")

    col1, col2 = st.columns(2)

    with col1:

        filter_prediction = st.selectbox(
            "Filter by Classification",
            ["All", "Normal", "Suspicious"]
        )

    with col2:

        search = st.text_input(
            "Search Player ID or Name",
            placeholder="Enter player ID or name"
        )

    params = {"limit": 500}

    if filter_prediction != "All":
        params["prediction"] = filter_prediction

    if search.strip():
        params["search"] = search.strip()

    data = api_get("/history", params=params)

    if data is not None:

        records = data.get("history", [])

        st.caption(f"Found {len(records)} records")

        if records:

            display_rows = []

            for item in records:

                probability = item.get("model_probability")

                display_rows.append({
                    "Record ID": f"#{item['id']}",
                    "Date": item.get("created_at", "-"),
                    "Player ID": item.get("player_id") or "-",
                    "Classification": item.get("prediction", "-"),
                    "Probability": (
                        f"{probability * 100:.2f}%"
                        if probability is not None
                        else "N/A"
                    )
                })

            st.dataframe(
                pd.DataFrame(display_rows),
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.markdown("### View Record Details")

            record_ids = [
                int(item["id"])
                for item in records
            ]

            selected_id = st.selectbox(
                "Choose a record",
                record_ids,
                format_func=lambda x: f"Prediction Record #{x}"
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "View Player Details",
                    use_container_width=True
                ):

                    detail = api_get(
                        f"/history/{selected_id}"
                    )

                    if detail:
                        st.session_state["selected_record"] = detail

            with col2:

                if st.button(
                    "Delete Record",
                    use_container_width=True
                ):

                    if api_delete(
                        f"/history/{selected_id}"
                    ):

                        st.session_state.pop(
                            "selected_record",
                            None
                        )

                        st.success("Record deleted successfully.")
                        st.rerun()

            if "selected_record" in st.session_state:

                st.divider()

                show_record_details(
                    st.session_state["selected_record"]
                )

        else:

            st.info("No matching prediction records found.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "🎮 Free Fire Player Detection | "
    "Powered by FastAPI, Streamlit and Random Forest"
)
