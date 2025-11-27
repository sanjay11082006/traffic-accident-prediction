# app.py — Streamlit app with: Pick sample, Predict by State, Upload CSV, Manual input
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Traffic Accident Predictor", layout="wide")
st.title("Traffic Accident Predictor (India) — with Manual Input & State Prediction")

# ----------------------
# Load model and dataset
# ----------------------
@st.cache_resource
def load_model():
    return joblib.load("traffic_accident_model.pkl")

@st.cache_data
def load_dataset():
    return pd.read_csv("final_accident_dataset.csv")

# Load once
model = load_model()
df = load_dataset()

# Feature columns expected by the model
feature_columns = [c for c in df.columns if c != 'AccidentOccurred']

# Identify state dummy columns (created by get_dummies)
state_prefix = "State/UT/City_"
state_cols = [c for c in feature_columns if c.startswith(state_prefix)]
# Human-readable state names extracted from dummy columns
state_names = [c.replace(state_prefix, "") for c in state_cols]

st.sidebar.header("Input mode")
mode = st.sidebar.selectbox("Choose input method:", [
    "Pick sample from dataset (recommended)",
    "Predict by State (from dataset)",
    "Upload single-row CSV",
    "Manual input (form)"
])

if st.sidebar.checkbox("Show expected feature columns"):
    st.sidebar.write(feature_columns[:200])  # show first 200 to avoid overflow

input_row = None

# -------------------------
# Option 1: Pick sample row
# -------------------------
if mode == "Pick sample from dataset (recommended)":
    st.subheader("Pick a sample row from the dataset")
    sample_count = st.slider("Number of example rows to show", min_value=5, max_value=100, value=20, step=5)
    st.dataframe(df.head(sample_count))
    idx = st.number_input("Enter row index (0-based) from above to pick for prediction", min_value=0, max_value=len(df)-1, value=0)
    input_row = df.drop(columns=['AccidentOccurred'], errors='ignore').iloc[[int(idx)]]
    st.write("Selected input (features):")
    st.dataframe(input_row.T)
# -------------------------
# Option 2: Predict by State (robust)
# -------------------------
elif mode == "Predict by State (from dataset)":
    st.subheader("Predict Accident for a Selected State / UT / City (robust)")

    # Try to find an original state column (fuzzy)
    state_col = None
    for c in df.columns:
        if 'state' in c.lower() and ('city' in c.lower() or 'ut' in c.lower() or 'state' in c.lower()):
            state_col = c
            break
        if c.lower() == 'state' or c.lower().startswith('state/'):
            state_col = c
            break

    # Detect one-hot/dummy columns for states if present
    # (we previously created state_prefix = "State/UT/City_" earlier in the file)
    state_prefixes = [p for p in [state_prefix, state_prefix.replace("/", "_"), "State_", "state_"]]
    state_dummy_cols = []
    for pref in state_prefixes:
        state_dummy_cols = [c for c in df.columns if c.startswith(pref)]
        if state_dummy_cols:
            state_prefix_used = pref
            break
    else:
        state_prefix_used = state_prefix  # fallback to original prefix variable

    # CASE A: original state column exists
    if state_col and state_col in df.columns:
        unique_states = df[state_col].dropna().unique()
        selected_state = st.selectbox("Choose a State / UT / City", unique_states)

        # Filter the dataset rows matching selection
        state_rows = df[df[state_col] == selected_state]

        if state_rows.empty:
            st.error("No data found for this state.")
            input_row = None
        else:
            # If multiple rows exist for the state (cities etc.), aggregate numeric columns by sum
            numeric_cols = state_rows.select_dtypes(include='number').columns.tolist()
            # Keep non-numeric/dummy columns as is (we will drop them later)
            agg_row = state_rows[numeric_cols].sum().to_frame().T
            # For non-numerics: try to preserve first row's non-numeric values (not required for model)
            # Reconstruct input_row with feature_columns order: if feature_columns include one-hot dummies, these will be zeros here
            # Build base zero dict:
            base = {c: 0 for c in feature_columns}
            # Fill numeric aggregated values into base where column names match
            for col in agg_row.columns:
                if col in base:
                    base[col] = agg_row.iloc[0][col]
            # If the original state column is present in feature_columns, set it (though ML model likely uses dummies)
            if state_col in base:
                base[state_col] = selected_state
            # If one-hot columns exist, set the matching dummy to 1 if present
            # find matching dummy column name(s)
            for dummy in state_dummy_cols:
                # extract name part after prefix
                name_part = dummy.replace(state_prefix_used, "")
                if str(name_part).strip().lower() == str(selected_state).strip().lower():
                    base[dummy] = 1
            input_row = pd.DataFrame([base], columns=feature_columns)
            st.write("Constructed feature vector (aggregated numeric sums for state):")
            st.dataframe(input_row.T)

    # CASE B: original column missing but state dummy columns exist
    elif state_dummy_cols:
        # Extract human readable names from dummy columns
        state_names_from_dummy = [c.replace(state_prefix_used, "") for c in state_dummy_cols]
        selected_state = st.selectbox("Choose a State / UT / City (from dummy columns)", state_names_from_dummy)

        # Find rows where that dummy column == 1
        dummy_col_name = state_prefix_used + selected_state
        if dummy_col_name not in df.columns:
            # try alternative formatting (spaces <-> underscores)
            alt = dummy_col_name.replace(" ", "_")
            if alt in df.columns:
                dummy_col_name = alt

        # filter rows that belong to this state
        state_rows = df[df.get(dummy_col_name, 0) == 1]

        if state_rows.empty:
            st.error("No rows found matching the selected dummy column. The dataset may have different dummy naming.")
            input_row = None
        else:
            # aggregate numeric columns for the state (sum)
            numeric_cols = state_rows.select_dtypes(include='number').columns.tolist()
            agg_row = state_rows[numeric_cols].sum().to_frame().T
            base = {c: 0 for c in feature_columns}
            for col in agg_row.columns:
                if col in base:
                    base[col] = agg_row.iloc[0][col]
            # set the dummy to 1
            if dummy_col_name in base:
                base[dummy_col_name] = 1
            input_row = pd.DataFrame([base], columns=feature_columns)
            st.write("Constructed feature vector (aggregated numeric sums for state from dummy columns):")
            st.dataframe(input_row.T)

    # CASE C: neither present
    else:
        st.error("Cannot find a State column nor state dummy columns in the dataset. Please check your final_accident_dataset.csv. Show 'feature columns' in the sidebar to inspect.")
        input_row = None

# -------------------------
# Option 3: Upload CSV row
# -------------------------
elif mode == "Upload single-row CSV":
    st.subheader("Upload a single-row CSV with the same columns as the training dataset")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file)
        if 'AccidentOccurred' in uploaded_df.columns:
            uploaded_df = uploaded_df.drop(columns=['AccidentOccurred'])
        missing = [c for c in feature_columns if c not in uploaded_df.columns]
        extra = [c for c in uploaded_df.columns if c not in feature_columns]
        if missing:
            st.error(f"Uploaded CSV is missing columns required by the model (first 10 shown): {missing[:10]}")
        else:
            # Reorder/trim to model features
            input_row = uploaded_df[feature_columns]
            st.write("Using uploaded data (trimmed/reordered to match model):")
            st.dataframe(input_row.T)

# -------------------------
# Option 4: Manual Input UI
# -------------------------
elif mode == "Manual input (form)":
    st.subheader("Manual input — provide a few key inputs and the app will build the feature vector")

    # Helper to find exact column name matching keywords (fuzzy)
    def find_col_by_keywords(cols, keywords):
        for k in keywords:
            for c in cols:
                if k.lower() in c.lower():
                    return c
        return None

    # Detect common numeric columns by fuzzy search
    road_cases_col = find_col_by_keywords(feature_columns, ["road_accidents", "road accidents", "Road_Accidents_-_Cases"])
    rail_cases_col = find_col_by_keywords(feature_columns, ["railway_accidents", "railway accidents", "Railway_Accidents_-_Cases"])
    rail_cross_cases_col = find_col_by_keywords(feature_columns, ["railway_crossing", "railway crossing", "Railway_Crossing_Accidents_-_Cases"])
    injured_col = find_col_by_keywords(feature_columns, ["Total_Traffic_Accidents", "injured", "Total_Traffic_Accidents_-_Injured"])
    died_col = find_col_by_keywords(feature_columns, ["died", "Total_Traffic_Accidents_-_Died"])

    st.write("Detected columns (for mapping):")
    st.write({
        "road_cases_col": road_cases_col,
        "rail_cases_col": rail_cases_col,
        "rail_cross_cases_col": rail_cross_cases_col,
        "injured_col": injured_col,
        "died_col": died_col
    })

    # Manual input form
    with st.form("manual_input_form"):
        st.markdown("### Choose State / City")
        if state_names:
            selected_state = st.selectbox("State / City", ["(none)"] + state_names, index=0)
        else:
            st.info("No state dummy columns detected in the model. State selection will be ignored.")
            selected_state = "(none)"

        st.markdown("### Enter numeric values")
        road_cases_val = st.number_input("Road Accidents - Cases (numeric)", min_value=0, value=0, step=1)
        rail_cases_val = st.number_input("Railway Accidents - Cases (numeric)", min_value=0, value=0, step=1)
        rail_cross_cases_val = st.number_input("Railway Crossing Accidents - Cases (numeric)", min_value=0, value=0, step=1)
        injured_val = st.number_input("Total Injured (numeric)", min_value=0, value=0, step=1)
        died_val = st.number_input("Total Died (numeric)", min_value=0, value=0, step=1)

        submitted = st.form_submit_button("Create feature vector")

    if submitted:
        # Build a zero-filled dict for all feature columns
        input_dict = {c: 0 for c in feature_columns}
        # Fill detected numeric columns
        if road_cases_col:
            input_dict[road_cases_col] = road_cases_val
        if rail_cases_col:
            input_dict[rail_cases_col] = rail_cases_val
        if rail_cross_cases_col:
            input_dict[rail_cross_cases_col] = rail_cross_cases_val
        if injured_col:
            input_dict[injured_col] = injured_val
        if died_col:
            input_dict[died_col] = died_val

        # Total cases column if present — attempt to set
        total_cases_col = find_col_by_keywords(feature_columns, ["Total_Traffic_Accidents_-_Cases", "total_traffic_accidents", "total traffic accidents"])
        if total_cases_col:
            input_dict[total_cases_col] = input_dict.get(road_cases_col, 0) + input_dict.get(rail_cases_col, 0) + input_dict.get(rail_cross_cases_col, 0)

        # AccidentIntensity (normalize by dataset max if present)
        acc_int_col = find_col_by_keywords(feature_columns, ["accidentintensity", "accident_intensity"])
        if acc_int_col and total_cases_col:
            max_total = df[total_cases_col].max() if total_cases_col in df.columns else 1
            input_dict[acc_int_col] = (input_dict[total_cases_col] / max_total) if max_total else 0

        # Road_Railway_Ratio if present
        rr_ratio_col = find_col_by_keywords(feature_columns, ["road_railway_ratio", "roadrailway"])
        if rr_ratio_col:
            input_dict[rr_ratio_col] = input_dict.get(road_cases_col, 0) / (input_dict.get(rail_cases_col, 0) + 1)

        # HighAccidentState if present
        high_col = find_col_by_keywords(feature_columns, ["highaccidentstate", "high_accident_state"])
        if high_col and total_cases_col:
            avg_val = df[total_cases_col].mean()
            input_dict[high_col] = 1 if input_dict[total_cases_col] > avg_val else 0

        # Set selected state dummy to 1
        if selected_state != "(none)" and state_cols:
            target_col = state_prefix + selected_state
            if target_col in input_dict:
                input_dict[target_col] = 1
            else:
                alt = target_col.replace(" ", "_")
                if alt in input_dict:
                    input_dict[alt] = 1

        # Construct DataFrame with the exact feature columns order
        input_row = pd.DataFrame([input_dict], columns=feature_columns)
        st.write("Constructed feature vector (first 50 columns shown):")
        st.dataframe(input_row.iloc[:, :50].T)

# -------------------------
# Predict button (shared)
# -------------------------
if input_row is not None:
    if st.button("Predict"):
        # Ensure numeric conversion where possible
        input_row_num = input_row.copy()
        for col in input_row_num.columns:
            input_row_num[col] = pd.to_numeric(input_row_num[col], errors='ignore')

        try:
            # For classifiers that support predict_proba
            prob = None
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(input_row_num)[:, 1]
            pred = model.predict(input_row_num)
            st.success(f"Prediction: **{int(pred[0])}**  (1 = Accident occurred, 0 = No accident)")
            if prob is not None:
                st.info(f"Predicted probability of accident: **{prob[0]:.3f}**")
            # Feature importances if model exposes them
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                fi = pd.Series(importances, index=feature_columns).sort_values(ascending=False).head(10)
                st.write("Top feature importances (approx):")
                st.dataframe(fi)
        except Exception as e:
            st.error(f"Prediction failed. Error: {e}")
            st.write("Make sure the input columns exactly match model features and types.")

st.markdown("---")
st.write("If you'd like a simpler manual UI (limited inputs) or additional visualizations (maps, charts), I can add them.")

