import streamlit as st
import joblib
import re

# Page configuration
st.set_page_config(
    page_title="CineAI | Movie Intelligence",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/movie_genre_model.pkl")


model = load_model()


# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Custom styling
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background-color: #11110F;
    color: #F1EBDD;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header, #MainMenu, footer {
    visibility: hidden;
}

.brand {
    font-family: 'Playfair Display', serif;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #F1EBDD;
}

.brand span {
    color: #B6A78D;
}

.top-label {
    color: #B6A78D;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 600;
}

.hero {
    padding-top: 90px;
    padding-bottom: 55px;
}

.eyebrow {
    color: #B6A78D;
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 600;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(38px, 5vw, 65px);
    line-height: 1.15;
    color: #F1EBDD;
    margin-top: 18px;
    margin-bottom: 20px;
    max-width: 850px;
}

.hero-title span {
    color: #B6A78D;
}

.hero-description {
    color: #AAA69D;
    font-size: 15px;
    line-height: 1.8;
    max-width: 650px;
}

.section-heading {
    color: #F1EBDD;
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    margin-top: 20px;
}

.section-caption {
    color: #969187;
    font-size: 13px;
    margin-bottom: 18px;
}

div[data-testid="stTextArea"] textarea {
    background-color: #1B1A17;
    color: #F1EBDD;
    border: 1px solid #403C34;
    border-radius: 5px;
    font-size: 15px;
    padding: 18px;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #B6A78D;
    box-shadow: none;
}

.stButton > button {
    background-color: #E9E0D0;
    color: #171512;
    border: 1px solid #E9E0D0;
    border-radius: 3px;
    padding: 12px 25px;
    font-weight: 700;
    height: 48px;
}

.stButton > button:hover {
    background-color: #B6A78D;
    color: #11110F;
    border-color: #B6A78D;
}

.result-panel {
    background-color: #1B1A17;
    border: 1px solid #403C34;
    padding: 30px;
    margin-top: 20px;
    border-radius: 5px;
}

.result-label {
    color: #B6A78D;
    font-size: 11px;
    letter-spacing: 2px;
}

.result-genre {
    color: #F1EBDD;
    font-family: 'Playfair Display', serif;
    font-size: 40px;
    margin-top: 10px;
}

.footer {
    border-top: 1px solid #38352F;
    margin-top: 80px;
    padding-top: 25px;
    color: #817D74;
    font-size: 11px;
    letter-spacing: 1px;
}

hr {
    border-color: #38352F;
}

div[data-testid="stProgress"] > div > div {
    background-color: #B6A78D;
}

</style>
""", unsafe_allow_html=True)


# Header
left, right = st.columns([1, 1])

with left:
    st.markdown(
        '<div class="brand">CINEAI<span>.</span></div>',
        unsafe_allow_html=True
    )

with right:
    st.markdown(
        '<div style="text-align:right; padding-top:12px;" class="top-label">MOVIE INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

st.divider()


# Hero section
st.markdown(
    '<div class="hero">'
    '<div class="eyebrow">NATURAL LANGUAGE PROCESSING / 001</div>'
    '<div class="hero-title">Understand the story.<br>'
    '<span>Identify the genre.</span></div>'
    '<div class="hero-description">'
    'CineAI analyses movie storylines using Natural Language Processing '
    'and Machine Learning to identify their most likely genre.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# Movie analysis section
st.markdown(
    '<div class="section-heading">Movie Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">'
    'Enter a movie storyline to generate a genre prediction.'
    '</div>',
    unsafe_allow_html=True
)


# User input
description = st.text_area(
    "Movie description",
    placeholder="Example: An astronaut travels to a distant planet and discovers an unknown civilization...",
    height=180,
    max_chars=2000,
    label_visibility="collapsed"
)

st.caption(f"{len(description)} / 2000 characters")

analyse = st.button(
    "Analyse Story  →",
    use_container_width=True
)


# Prediction
if analyse:

    if not description.strip():

        st.warning("Please enter a movie description.")

    elif len(description.strip().split()) < 5:

        st.warning("Please enter a more detailed movie storyline.")

    else:

        cleaned_text = preprocess_text(description)

        prediction = model.predict([cleaned_text])[0]

        probabilities = model.predict_proba([cleaned_text])[0]

        classes = model.named_steps["classifier"].classes_

        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True
        )

        st.divider()

        st.markdown(
            '<div class="result-label">ANALYSIS RESULT</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="result-panel">'
            f'<div class="result-label">PREDICTED GENRE</div>'
            f'<div class="result-genre">{prediction}</div>'
            f'<p style="color:#AAA69D;">'
            f'The model classified the submitted storyline as {prediction}.'
            f'</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.markdown("### Genre Probability Distribution")

        for genre, probability in ranked:

            percentage = float(probability) * 100

            st.markdown(
                f"**{genre}** &nbsp; "
                f"<span style='color:#B6A78D'>"
                f"{percentage:.2f}%</span>",
                unsafe_allow_html=True
            )

            st.progress(float(probability))

        st.caption(
            "These are estimated model scores, not guaranteed prediction accuracy."
        )


# Technical overview
st.divider()

st.markdown("### Technical Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**01 / Text Processing**")
    st.caption("Text cleaning and TF-IDF feature extraction.")

with col2:
    st.markdown("**02 / Classification**")
    st.caption("Multinomial Naive Bayes machine learning model.")

with col3:
    st.markdown("**03 / Prediction**")
    st.caption("Automated classification across 10 movie genres.")


# Footer
st.markdown(
    '<div class="footer">'
    'CINEAI. &nbsp; | &nbsp; MOVIE INTELLIGENCE<br><br>'
    'DEVELOPED FOR SAM AI TECHNOLOGIES INTERNSHIP'
    '</div>',
    unsafe_allow_html=True
)