import os

import requests
import streamlit as st
from dotenv import load_dotenv

from production_app.schemas import PatientFeatures

load_dotenv()

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_SECONDS = 5

FEATURES = [field.alias for field in PatientFeatures.model_fields.values()]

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
LABEL_COLORS = {"malignant": "#E24B4A", "benign": "#1D9E75"}


def load_example(example: dict[str, float]) -> None:
    for name, value in example.items():
        st.session_state[name] = value


@st.cache_data(ttl=10)
def check_health(api_url: str) -> tuple[bool, str]:
    try:
        response = requests.get(f"{api_url}/health", timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.RequestException:
        return False, "API not reachable"
    if response.status_code == 200:
        return True, "Model ready"
    return False, "Model not available"


def probability_bar(name: str, probability: float) -> str:
    """Return the HTML for one labeled, colored probability bar."""
    color = LABEL_COLORS[name]
    return (
        '<div style="margin-top: 14px;">'
        '<div style="display: flex; justify-content: space-between; font-size: 14px;">'
        f"<span>{name.capitalize()}</span><span>{probability:.1%}</span>"
        "</div>"
        '<div style="background: #2A2D35; border-radius: 6px; height: 8px; margin-top: 6px;">'
        f'<div style="width: {probability * 100:.1f}%; background: {color}; '
        'height: 8px; border-radius: 6px;"></div>'
        "</div>"
        "</div>"
    )


def show_result(result: dict) -> None:
    """Show the predicted label and the probability of each class in one card."""
    label = result["label"]
    color = LABEL_COLORS[label]
    bars = "".join(
        probability_bar(name, probability) for name, probability in result["probabilities"].items()
    )
    st.markdown(
        f'<div style="border: 1px solid {color}; background: {color}1A; '
        'border-radius: 12px; padding: 20px 24px;">'
        '<div style="display: flex; justify-content: space-between; align-items: baseline;">'
        f'<span style="font-size: 28px; font-weight: 600; color: {color};">'
        f"{label.capitalize()}</span>"
        f'<span style="font-size: 13px; opacity: 0.7;">Class {result["predicted_class"]}</span>'
        "</div>"
        f"{bars}"
        "</div>",
        unsafe_allow_html=True,
    )


def show_validation_errors(response: requests.Response) -> None:
    """Show the 422 errors from the API in a readable list."""
    st.error("Some values are not valid:")
    for error in response.json().get("detail", []):
        field = error["loc"][-1]
        st.write(f"- **{field}**: {error['msg']}")


def predict(api_url: str, values: dict[str, float]) -> None:
    """Send the values to the API and show the result or a helpful error."""
    try:
        response = requests.post(f"{api_url}/predict", json=values, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.Timeout:
        st.error("The API took too long to answer. Please try again.")
        return
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the API at {api_url}. Make sure it is running.")
        return

    if response.status_code == 200:
        show_result(response.json())
    elif response.status_code == 422:
        show_validation_errors(response)
    elif response.status_code == 503:
        st.error("The model is not available. Train it first: `uv run python run.py train`")
    else:
        st.error(f"Unexpected response from the API (status {response.status_code}).")


st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🔬", layout="centered")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=DEFAULT_API_URL).rstrip("/")
    is_ready, status_message = check_health(api_url)
    if is_ready:
        st.success(status_message)
    else:
        st.error(status_message)
    st.caption("Educational project. Not medical advice.")

st.title("🔬 Breast cancer classifier")
st.write(f"Enter the {len(FEATURES)} cell measurements, then click **Predict**.")

example_left, example_right = st.columns(2)
example_left.button(
    "Load malignant example",
    on_click=load_example,
    args=(MALIGNANT_EXAMPLE,),
    width="stretch",
)
example_right.button(
    "Load benign example", on_click=load_example, args=(BENIGN_EXAMPLE,), width="stretch"
)

with st.container(border=True):
    st.markdown("**Cell measurements**")
    columns = st.columns(2)
    for index, name in enumerate(FEATURES):
        with columns[index % 2]:
            st.number_input(name.capitalize(), min_value=0.0, value=None, format="%g", key=name)
if st.button("Predict", type="primary", width="stretch"):
    values = {name: st.session_state[name] for name in FEATURES}
    missing = [name for name, value in values.items() if value is None]
    if missing:
        st.warning(f"Please fill in all fields. Missing: {', '.join(missing)}")
    else:
        predict(api_url, values)
