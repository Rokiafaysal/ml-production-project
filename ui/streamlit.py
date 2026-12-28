import os

import requests
import streamlit as st
from dotenv import load_dotenv

from production_app.data import load_data
from production_app.schemas import PatientFeatures

load_dotenv()

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_SECONDS = 5

FEATURES = [field.alias for field in PatientFeatures.model_fields.values()]

GROUPS = {
    "Error values": (" error", "How much the cells differ from each other"),
    "Worst values": ("worst ", "The most extreme cells in the image"),
}

MALIGNANT_EXAMPLE = {
    "mean area": 1001.0,
    "radius error": 1.095,
    "area error": 153.4,
    "worst radius": 25.38,
    "worst texture": 17.33,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst smoothness": 0.1622,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
}
BENIGN_EXAMPLE = {
    "mean area": 520.0,
    "radius error": 0.1852,
    "area error": 14.67,
    "worst radius": 14.5,
    "worst texture": 20.49,
    "worst perimeter": 96.09,
    "worst area": 630.5,
    "worst smoothness": 0.1312,
    "worst concavity": 0.189,
    "worst concave points": 0.07283,
}
LABEL_COLORS = {"malignant": "#F87171", "benign": "#4ADE80"}
LABEL_ICONS = {"malignant": "⚠\ufe0e", "benign": ""}
TRACK_COLOR = "#2A2A33"

PAGE_STYLE = """
<style>
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"],
[data-testid="stNumberInputClearButton"] {
    display: none;
}
[data-testid="stNumberInputContainer"] {
    height: 50px;
    border-radius: 10px !important;
    border-color: #2E2E38 !important;
    background: #18181E !important;
}
[data-testid="stNumberInputContainer"]:hover {
    border-color: #4A4A57 !important;
}
[data-testid="stNumberInputContainer"]:focus-within {
    border-color: #C97A9B !important;
    box-shadow: 0 0 0 3px #C97A9B33;
}
[data-testid="stNumberInputField"] {
    font-size: 17px;
    font-weight: 500;
    padding-left: 14px;
}
[data-testid="stNumberInput"] label p {
    font-size: 15px;
}
</style>
"""


@st.cache_data
def feature_ranges() -> dict[str, tuple[float, float, float]]:
    """Return the min, median and max of each feature in the dataset."""
    X, _ = load_data()
    return {name: (X[name].min(), X[name].median(), X[name].max()) for name in FEATURES}


@st.cache_data(ttl=10)
def check_health(api_url: str) -> bool:
    try:
        response = requests.get(f"{api_url}/health", timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.RequestException:
        return False
    return response.status_code == 200


def call_predict(api_url: str, values: dict[str, float]) -> tuple[str, object]:
    """Send the values to the API. Return the kind of outcome and its content."""
    try:
        response = requests.post(f"{api_url}/predict", json=values, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.Timeout:
        return "error", "The API took too long to answer. Please try again."
    except requests.exceptions.ConnectionError:
        return "error", f"Cannot reach the API at {api_url}. Make sure it is running."

    if response.status_code == 200:
        return "result", response.json()
    if response.status_code == 422:
        errors = [(e["loc"][-1], e["msg"]) for e in response.json().get("detail", [])]
        return "invalid", errors
    if response.status_code == 503:
        return "error", "The model is not available. Train it first."
    return "error", f"Unexpected response from the API (status {response.status_code})."


def load_example(example: dict[str, float]) -> None:
    for name, value in example.items():
        st.session_state[name] = value
    st.session_state.outcome = None
    st.session_state.unusual = []


def run_prediction(api_url: str) -> None:
    values = {name: st.session_state[name] for name in FEATURES}
    missing = [name for name, value in values.items() if value is None]
    if missing:
        st.session_state.outcome = ("missing", missing)
        return

    st.session_state.outcome = call_predict(api_url, values)
    ranges = feature_ranges()
    st.session_state.unusual = [
        name for name, value in values.items() if not ranges[name][0] <= value <= ranges[name][2]
    ]


# ---------- Small HTML pieces ----------


def status_badge(is_ready: bool) -> str:
    color, text = ("#4ADE80", "Model ready") if is_ready else ("#F87171", "API offline")
    return (
        f'<div style="text-align: right; margin-top: 18px;">'
        f'<span style="border: 1px solid {color}; color: {color}; border-radius: 999px; '
        f'padding: 6px 14px; font-size: 13px;">● {text}</span></div>'
    )


def probability_bar(name: str, probability: float) -> str:
    color = LABEL_COLORS[name]
    return (
        '<div style="margin-top: 14px;">'
        '<div style="display: flex; justify-content: space-between; font-size: 14px;">'
        f"<span>{name.capitalize()}</span><span>{probability:.1%}</span></div>"
        f'<div style="background: {TRACK_COLOR}; border-radius: 6px; '
        'height: 8px; margin-top: 6px;">'
        f'<div style="width: {probability * 100:.1f}%; background: {color}; '
        'height: 8px; border-radius: 6px;"></div></div></div>'
    )


def range_hint(low: float, high: float) -> str:
    return (
        '<div style="margin-top: -8px; margin-bottom: 10px; font-size: 12px; opacity: 0.55;">'
        f"Usual: {low:g} – {high:g}</div>"
    )


def result_card(result: dict) -> str:
    label = result["label"]
    color = LABEL_COLORS[label]
    confidence = result["probabilities"][label]
    bars = "".join(probability_bar(n, p) for n, p in result["probabilities"].items())
    return (
        f'<div style="border: 1px solid {color}55; border-left: 5px solid {color}; '
        f'background: {color}14; border-radius: 12px; padding: 22px 24px; margin-bottom: 14px;">'
        '<div style="font-size: 12px; letter-spacing: 1.5px; opacity: 0.6;">PREDICTION</div>'
        f'<div style="font-size: 34px; font-weight: 700; color: {color}; margin: 4px 0;">'
        f"{LABEL_ICONS[label]} {label.capitalize()}</div>"
        f'<div style="font-size: 14px; opacity: 0.75;">Model probability {confidence:.1%}</div>'
        f'<hr style="border: none; border-top: 1px solid {TRACK_COLOR}; margin: 18px 0 4px;">'
        f"{bars}</div>"
    )


def show_group(title: str, columns_count: int) -> None:
    ranges = feature_ranges()
    marker, description = GROUPS[title]
    names = [name for name in FEATURES if marker in name]
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(description)
        columns = st.columns(columns_count, gap="medium")
        for index, name in enumerate(names):
            label = name.replace(marker.strip(), "").strip().capitalize()
            low, median, high = ranges[name]
            with columns[index % columns_count]:
                st.number_input(
                    label,
                    min_value=0.0,
                    value=None,
                    format="%g",
                    key=name,
                    placeholder=f"e.g. {median:g}",
                )
                st.markdown(range_hint(low, high), unsafe_allow_html=True)


def show_inputs() -> None:
    show_group("Error values", 2)
    show_group("Worst values", 3)


def show_outcome() -> None:
    outcome = st.session_state.get("outcome")
    if outcome is None:
        with st.container(border=True):
            st.markdown("#### 🩺 No prediction yet")
            st.caption("Load an example or enter the values, then click **Predict**.")
        return

    kind, content = outcome
    if kind == "result":
        st.markdown(result_card(content), unsafe_allow_html=True)
        unusual = st.session_state.get("unusual", [])
        if unusual:
            st.warning(
                f"{len(unusual)} values are outside the usual range: {', '.join(unusual)}. "
                "The prediction may not be reliable."
            )
    elif kind == "missing":
        st.warning("Please fill in all fields. Missing: " + ", ".join(content))
    elif kind == "invalid":
        st.error("Some values are not valid:")
        for field, message in content:
            st.write(f"- **{field}**: {message}")
    else:
        st.error(content)


st.set_page_config(
    page_title="Breast Cancer Classifier",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(PAGE_STYLE, unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=DEFAULT_API_URL).rstrip("/")
    st.divider()
    st.markdown("**About the model**")
    st.caption(f"Logistic Regression, trained on {len(FEATURES)} features selected with RFE.")

header_left, header_right = st.columns([4, 1])
with header_left:
    st.title("🩺 Breast Cancer Classifier")
    st.caption("Predicts if a breast tumor is malignant or benign from cell measurements.")
with header_right:
    st.markdown(status_badge(check_health(api_url)), unsafe_allow_html=True)

input_column, result_column = st.columns([2, 1], gap="large")

with input_column:
    left, right = st.columns(2)
    left.button(
        "Load malignant example",
        on_click=load_example,
        args=(MALIGNANT_EXAMPLE,),
        width="stretch",
    )
    right.button(
        "Load benign example", on_click=load_example, args=(BENIGN_EXAMPLE,), width="stretch"
    )
    show_inputs()
    st.button("Predict", type="primary", on_click=run_prediction, args=(api_url,), width="stretch")

with result_column:
    st.subheader("Result")
    show_outcome()
    st.caption("Educational project. Not medical advice.")
