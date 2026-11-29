from pathlib import Path
import joblib
import numpy as np
import streamlit as st
from PIL import Image
from detector import extract_features
from train import ARTIFACT, DATA, train

st.set_page_config(page_title='Synthetic Image Lab', page_icon='🔎', layout='wide')
st.title('🔎 Synthetic Image Lab')
st.caption('Explore visual clues in labeled image collections. This baseline cannot verify image origin.')

with st.sidebar:
    st.header('Train a baseline')
    st.markdown('Add images to `data/real/` and `data/synthetic/`. For grouped evaluation, place each source in its own subfolder.')
    group_split = st.checkbox('Keep source folders together', value=False,
        help='Requires at least two immediate subfolders per class. This gives a more informative holdout than a random image split.')
    if st.button('Train model', type='primary', use_container_width=True):
        with st.spinner('Extracting features and training…'):
            try:
                train(DATA, ARTIFACT, group_split=group_split)
                st.success('Model trained. Refresh this page if the uploader was already open.')
            except SystemExit as exc:
                st.error(str(exc))
    st.divider()
    st.caption('Uploaded images are analyzed locally by this app.')

uploaded = st.file_uploader('Choose an image', type=['jpg','jpeg','png','webp','bmp','tif','tiff'])
if uploaded:
    image = Image.open(uploaded).convert('RGB')
    left, right = st.columns([1, 1.2])
    with left:
        st.image(image, caption=f'{image.width} × {image.height}', use_container_width=True)
    with right:
        if not Path(ARTIFACT).exists():
            st.info('No trained model yet. Add labeled images to both data folders, then train from the sidebar.')
        else:
            bundle = joblib.load(ARTIFACT)
            model = bundle['model']
            features = extract_features(image).reshape(1, -1)
            probability = float(model.predict_proba(features)[0, 1])
            confidence = max(probability, 1 - probability)
            if 0.4 <= probability <= 0.6:
                result = 'Inconclusive'
                st.subheader(result)
                st.metric('Synthetic score', f'{probability:.1%}')
                st.caption('The model is near its decision boundary for this image.')
            else:
                result = 'Synthetic-like' if probability > 0.6 else 'Real-like'
                st.subheader(result)
                st.metric('Synthetic score', f'{probability:.1%}')
                st.progress(confidence)
                st.caption(f'The model leans {confidence:.1%} toward **{result.lower()}**. This is not a calibrated probability of origin.')
            st.caption(f"Training evaluation split: **{bundle.get('split', 'unknown')}**")
            coefficients = model[-1].coef_[0]
            standardized = model[0].transform(features)[0]
            contributions = coefficients * standardized
            names = bundle.get('feature_names', [f'Feature {i}' for i in range(len(contributions))])
            order = np.argsort(np.abs(contributions))[-8:][::-1]
            st.markdown('**Features that influenced the score most**')
            st.bar_chart({names[i]: float(contributions[i]) for i in order})
            st.caption('These are feature contributions from a simple linear model, not highlighted image regions or causal explanations.')

st.divider()
st.markdown('**Interpret results carefully.** The model may learn dataset clues such as resizing, compression, camera processing, subjects, or generator fingerprints. Edits and unfamiliar generators can change predictions. A random holdout score is not evidence of real-world reliability.')

