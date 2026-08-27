from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from src.descriptors import calculate_descriptors, DESCRIPTOR_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "solubility_model.joblib"

st.set_page_config(
    page_title="MACHINE SPECTRA | Drug Discovery Assistant",
    page_icon="🧬",
    layout="wide",
)

st.markdown("""
<style>
.main-title {font-size: 3rem; font-weight: 800; margin-bottom: 0;}
.subtitle {font-size: 1.15rem; opacity: .8; margin-bottom: 1.5rem;}
.metric-card {padding: 1rem; border-radius: 14px; border: 1px solid rgba(128,128,128,.25);}
.small {font-size: .85rem; opacity: .75;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def solubility_category(logs):
    if logs >= -1:
        return "High solubility"
    if logs >= -3:
        return "Moderate solubility"
    return "Low solubility"

def predict_with_uncertainty(model, X):
    pred = float(model.predict(X)[0])
    tree_preds = np.array([tree.predict(X)[0] for tree in model.estimators_])
    std = float(tree_preds.std(ddof=1)) if len(tree_preds) > 1 else 0.0
    return pred, std

st.markdown('<div class="main-title">MACHINE SPECTRA</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Drug Discovery Assistant · Predicting aqueous solubility from molecular data</div>',
    unsafe_allow_html=True,
)

model = load_model()

if model is None:
    st.error("Model file not found.")
    st.info(
        "Run `python train_model.py` first. This creates "
        "`models/solubility_model.joblib`. Commit that file to GitHub before deploying."
    )
    st.stop()

with st.sidebar:
    st.header("Molecule input")
    smiles = st.text_input(
        "SMILES",
        value="CCO",
        help="Enter a valid SMILES string. Example: CCO is ethanol.",
    )
    examples = {
        "Ethanol": "CCO",
        "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "Ibuprofen": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    }
    selected = st.selectbox("Or choose an example", ["Custom"] + list(examples))
    if selected != "Custom":
        smiles = examples[selected]

    predict = st.button("🔬 Predict solubility", type="primary", use_container_width=True)

st.caption(
    "Model target: measured log solubility in mol/L (LogS). "
    "This is a computational research/education tool, not a clinical decision system."
)

if predict or smiles:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("Invalid SMILES. Please enter a valid molecular structure.")
        st.stop()

    descriptors = calculate_descriptors(mol)
    X = pd.DataFrame([descriptors], columns=DESCRIPTOR_NAMES)

    pred, uncertainty = predict_with_uncertainty(model, X)
    category = solubility_category(pred)

    left, right = st.columns([1, 2])

    with left:
        st.subheader("Molecular structure")
        image = Draw.MolToImage(mol, size=(420, 320))
        st.image(image, use_container_width=True)
        st.code(Chem.MolToSmiles(mol), language="text")

    with right:
        st.subheader("Prediction")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted LogS", f"{pred:.2f}")
        c2.metric("Tree spread", f"±{uncertainty:.2f}")
        c3.metric("Category", category)

        st.markdown("### Molecular descriptors")
        desc_df = pd.DataFrame({
            "Descriptor": DESCRIPTOR_NAMES,
            "Value": [descriptors[n] for n in DESCRIPTOR_NAMES],
        })
        st.dataframe(desc_df, use_container_width=True, hide_index=True)

        st.markdown("### Interpretation")
        st.write(
            f"The model predicts an aqueous solubility of approximately "
            f"**{pred:.2f} log10(mol/L)**. Lower LogS values indicate lower "
            f"aqueous solubility. The tree-to-tree spread (±{uncertainty:.2f}) "
            f"is a simple model-uncertainty signal, not a calibrated confidence interval."
        )

with st.expander("About the project"):
    st.markdown("""
**MACHINE SPECTRA — Drug Discovery Assistant**

This student project uses RDKit molecular descriptors and a Random Forest
regression model trained on the Delaney/ESOL aqueous-solubility dataset.

Pipeline:

`SMILES → RDKit descriptors → Random Forest → predicted LogS`

The Delaney dataset contains measured aqueous-solubility values for chemical
compounds and is commonly used as a small benchmark for molecular solubility
prediction.
""")
