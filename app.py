
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


# --------------------------------------------------
# 2. LOAD MODELS AND DATA
# --------------------------------------------------

@st.cache_resource
def load_models():
    regression_model = joblib.load(
        MODEL_DIR / "rating_regression_model.pkl"
    )

    classification_model = joblib.load(
        MODEL_DIR / "visit_mode_classification_model.pkl"
    )

    recommendation_model = joblib.load(
        MODEL_DIR / "attraction_recommendation_model.pkl"
    )

    return (
        regression_model,
        classification_model,
        recommendation_model
    )


@st.cache_data
def load_data():
    master = pd.read_csv(DATA_DIR / "master_dataset.csv")
    attractions = pd.read_csv(DATA_DIR / "attraction_info.csv")

    return master, attractions


regression_model, classification_model, recommendation_model = load_models()
df, attraction_info = load_data()

item_similarity_df = recommendation_model["similarity_matrix"]


# --------------------------------------------------
# 3. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Tourism Experience Analytics")
st.caption(
    "Machine Learning Based Rating Prediction, "
    "Visit Mode Classification and Attraction Recommendation"
)

st.divider()


# --------------------------------------------------
# 4. PREPARE DROPDOWN VALUES
# --------------------------------------------------

def get_options(column):
    return sorted(
        df[column].dropna().astype(int).unique().tolist()
    )


attraction_ids = sorted(
    attraction_info["AttractionId"].dropna().astype(int).unique()
)

attraction_names = (
    attraction_info
    .set_index("AttractionId")["Attraction"]
    .to_dict()
)

mode_lookup = (
    df.dropna(subset=["VisitMode"])
    .drop_duplicates("VisitMode")
    .set_index("VisitMode")["VisitModeName"]
    .to_dict()
)

year_options = get_options("VisitYear")
month_options = get_options("VisitMonth")

mode_options = get_options("VisitMode")
type_options = get_options("AttractionTypeId")
continent_options = get_options("ContinentId")
region_options = get_options("RegionId")
country_options = get_options("CountryId")


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.title("Project Navigation")

st.sidebar.write(
    "Explore the three machine learning modules."
)

st.sidebar.info(
    "Select a module from the tabs on the main page."
)


# --------------------------------------------------
# 6. APPLICATION TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "⭐ Rating Prediction",
    "🧠 Visit Mode Prediction",
    "📍 Attraction Recommendation"
])


# --------------------------------------------------
# TAB 1: RATING PREDICTION
# --------------------------------------------------

with tab1:

    st.subheader("Attraction Rating Prediction")

    st.write(
        "Predict the expected rating of a tourist attraction "
        "using historical tourism data."
    )

    col1, col2 = st.columns(2)

    with col1:

        reg_year = st.selectbox(
            "Visit Year",
            year_options,
            key="reg_year"
        )

        reg_month = st.selectbox(
            "Visit Month",
            month_options,
            key="reg_month"
        )

        reg_mode = st.selectbox(
            "Visit Mode",
            mode_options,
            format_func=lambda x: mode_lookup.get(x, str(x)),
            key="reg_mode"
        )

        reg_attraction = st.selectbox(
            "Attraction",
            attraction_ids,
            format_func=lambda x: (
                f"{x} - {attraction_names.get(x, 'Unknown')}"
            ),
            key="reg_attraction"
        )

    with col2:

        reg_type = st.selectbox(
            "Attraction Type ID",
            type_options,
            key="reg_type"
        )

        reg_continent = st.selectbox(
            "Continent ID",
            continent_options,
            key="reg_continent"
        )

        reg_region = st.selectbox(
            "Region ID",
            region_options,
            key="reg_region"
        )

        reg_country = st.selectbox(
            "Country ID",
            country_options,
            key="reg_country"
        )

    if st.button("Predict Rating", type="primary"):

        input_data = pd.DataFrame([{
            "VisitYear": reg_year,
            "VisitMonth": reg_month,
            "VisitMode": reg_mode,
            "AttractionId": reg_attraction,
            "AttractionTypeId": reg_type,
            "ContinentId": reg_continent,
            "RegionId": reg_region,
            "CountryId": reg_country
        }])

        categorical_cols = [
            "VisitMode", "AttractionId",
            "AttractionTypeId", "ContinentId",
            "RegionId", "CountryId"
        ]

        for col in categorical_cols:
            input_data[col] = input_data[col].astype("category")

        prediction = regression_model.predict(input_data)[0]

        st.success(
            f"Predicted Attraction Rating: {prediction:.2f} / 5"
        )


# --------------------------------------------------
# TAB 2: VISIT MODE CLASSIFICATION
# --------------------------------------------------

with tab2:

    st.subheader("Tourist Visit Mode Classification")

    st.write(
        "Predict the likely tourist visit mode "
        "based on the selected travel characteristics."
    )

    col1, col2 = st.columns(2)

    with col1:

        cls_year = st.selectbox(
            "Visit Year",
            year_options,
            key="cls_year"
        )

        cls_month = st.selectbox(
            "Visit Month",
            month_options,
            key="cls_month"
        )

        cls_attraction = st.selectbox(
            "Attraction",
            attraction_ids,
            format_func=lambda x: (
                f"{x} - {attraction_names.get(x, 'Unknown')}"
            ),
            key="cls_attraction"
        )

        cls_type = st.selectbox(
            "Attraction Type ID",
            type_options,
            key="cls_type"
        )

    with col2:

        cls_continent = st.selectbox(
            "Continent ID",
            continent_options,
            key="cls_continent"
        )

        cls_region = st.selectbox(
            "Region ID",
            region_options,
            key="cls_region"
        )

        cls_country = st.selectbox(
            "Country ID",
            country_options,
            key="cls_country"
        )

    if st.button("Predict Visit Mode", type="primary"):

        input_data = pd.DataFrame([{
            "VisitYear": cls_year,
            "VisitMonth": cls_month,
            "AttractionId": cls_attraction,
            "AttractionTypeId": cls_type,
            "ContinentId": cls_continent,
            "RegionId": cls_region,
            "CountryId": cls_country
        }])

        categorical_cols = [
            "AttractionId", "AttractionTypeId",
            "ContinentId", "RegionId", "CountryId"
        ]

        for col in categorical_cols:
            input_data[col] = input_data[col].astype("category")

        prediction = classification_model.predict(input_data)[0]

        predicted_mode = mode_lookup.get(
            prediction,
            str(prediction)
        )

        st.success(f"Predicted Visit Mode: {predicted_mode}")

        if hasattr(classification_model, "predict_proba"):

            probabilities = classification_model.predict_proba(
                input_data
            )[0]

            probability_df = pd.DataFrame({
                "Visit Mode": [
                    mode_lookup.get(c, str(c))
                    for c in classification_model.classes_
                ],
                "Probability (%)": probabilities * 100
            }).sort_values(
                "Probability (%)",
                ascending=False
            )

            st.write("Model Prediction Probabilities")

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# TAB 3: ATTRACTION RECOMMENDATION
# --------------------------------------------------

with tab3:

    st.subheader("Attraction Recommendation System")

    st.write(
        "Find attractions with similar historical "
        "user-rating patterns."
    )

    selected_attraction = st.selectbox(
        "Choose an Attraction",
        attraction_ids,
        format_func=lambda x: (
            f"{x} - {attraction_names.get(x, 'Unknown')}"
        ),
        key="recommendation_attraction"
    )

    top_n = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Get Recommendations", type="primary"):

        if selected_attraction not in item_similarity_df.columns:
            st.error("Selected attraction is not available.")
        else:

            similar = (
                item_similarity_df[selected_attraction]
                .drop(index=selected_attraction)
                .sort_values(ascending=False)
                .head(top_n)
                .rename("Similarity Score")
                .reset_index()
            )

            similar.columns = [
                "AttractionId",
                "Similarity Score"
            ]

            recommendations = similar.merge(
                attraction_info,
                on="AttractionId",
                how="left"
            )

            recommendations["Similarity Score"] *= 100

            recommendations = recommendations[
                [
                    "Attraction",
                    "AttractionType",
                    "AverageRating",
                    "TotalRatings",
                    "Similarity Score"
                ]
            ].rename(columns={
                "Attraction": "Recommended Attraction",
                "AttractionType": "Attraction Type",
                "AverageRating": "Average Rating",
                "TotalRatings": "Total Ratings",
                "Similarity Score": "Similarity (%)"
            })

            st.success("Recommendations generated successfully!")

            st.dataframe(
                recommendations.round(2),
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Tourism Experience Analytics | "
    "Machine Learning Internship Project"
)
