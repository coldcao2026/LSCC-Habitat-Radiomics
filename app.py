# -*- coding: utf-8 -*-
from pathlib import Path
import tempfile
import traceback
import pandas as pd
import streamlit as st
from lscc_all_models_predictor import run_all_models_single_case

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'models'
MODEL_PATHS = {
    'habitat': MODEL_DIR / 'habitat_model.pkl',
    'hf': MODEL_DIR / 'HF_model.pkl',
    'wt': MODEL_DIR / 'WT_model.pkl',
    'clinical': MODEL_DIR / 'clinical_model.pkl',
    'combined': MODEL_DIR / 'combined_model.pkl',
}

RESOURCE_DIR = BASE_DIR / 'resources'
EXAMPLE_DATA_FILE = RESOURCE_DIR / 'example_case.zip'
USER_MANUAL_FILE = RESOURCE_DIR / 'LSCC_LNM_User_Manual.md'

st.set_page_config(page_title='LSCC Cervical LNM Prediction Tool', page_icon='🧠', layout='wide')
st.title('LSCC Cervical Lymph Node Metastasis Prediction Tool')
st.markdown('This research application estimates the probability of **pathological cervical lymph node metastasis (LNM)** in laryngeal squamous cell carcinoma using four frozen models: **HF radiomics · WT radiomics · Clinical · Combined**.')
st.warning('Input MRI must already be geometrically registered to the T2WI reference space. Please upload images BEFORE N4 bias-field correction and BEFORE 1×1×1 mm³ resampling. The application performs these steps automatically.')

st.subheader('Resources')
resource_col1, resource_col2 = st.columns(2)

with resource_col1:
    st.markdown('**Example dataset**')
    st.caption(
        'Download a de-identified example case containing T2WI, T1C, DWI, and tumor mask files.'
    )
    if EXAMPLE_DATA_FILE.exists():
        st.download_button(
            'Download Example Dataset',
            data=EXAMPLE_DATA_FILE.read_bytes(),
            file_name='example_case.zip',
            mime='application/zip',
            use_container_width=True,
        )
    else:
        st.info(
            'Example dataset is not yet installed. Place `example_case.zip` '
            'in the `resources` folder.'
        )

with resource_col2:
    st.markdown('**User manual**')
    st.caption(
        'Download instructions for data preparation, clinical input, prediction, and result interpretation.'
    )
    if USER_MANUAL_FILE.exists():
        st.download_button(
            'Download User Manual',
            data=USER_MANUAL_FILE.read_bytes(),
            file_name='LSCC_LNM_User_Manual.md',
            mime='text/markdown',
            use_container_width=True,
        )
    else:
        st.info(
            'User manual is not yet installed. Place `LSCC_LNM_User_Manual.md` '
            'in the `resources` folder.'
        )

st.divider()

missing_models = [p.name for p in MODEL_PATHS.values() if not p.exists()]
if missing_models:
    st.error('Model files are missing from the models folder: ' + ', '.join(missing_models))

def save_upload(uploaded, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(uploaded.getbuffer())

def validate_file(uploaded, label):
    if uploaded is None:
        return f'{label} has not been uploaded.'
    name = uploaded.name.lower()
    if not (name.endswith('.nii.gz') or name.endswith('.nii')):
        return f'{label} must be a NIfTI file (.nii or .nii.gz).'
    return None

def class_label(prob):
    return 'Positive' if prob >= 0.5 else 'Negative'

st.subheader('1. Upload MRI and tumor mask')
c1, c2 = st.columns(2)
with c1:
    t2_file = st.file_uploader('T2WI', key='t2')
    dwi_file = st.file_uploader('DWI', key='dwi')
with c2:
    t1c_file = st.file_uploader('Contrast-enhanced T1WI (T1C)', key='t1c')
    mask_file = st.file_uploader('Primary-tumor mask', key='mask')

st.subheader('2. Enter clinical variables')
c1, c2, c3, c4 = st.columns(4)
with c1:
    cancer_type_label = st.selectbox('Type of laryngeal cancer', ['Glottic','Supraglottic','Subglottic'])
    type_value = {'Glottic':1,'Supraglottic':2,'Subglottic':3}[cancer_type_label]
with c2:
    t_stage_label = st.selectbox('Clinical T stage', ['T1','T2','T3','T4'])
    t_stage = {'T1':1,'T2':2,'T3':3,'T4':4}[t_stage_label]
with c3:
    mri_label = st.selectbox('MRI-reported nodal status', ['Negative','Positive'])
    mri_report = 0 if mri_label == 'Negative' else 1
with c4:
    differentiation_label = st.selectbox(
        "Pathological differentiation",
        [
            "Low differentiation",
            "Low-to-moderate differentiation",
            "Moderate differentiation",
            "Moderate-to-high differentiation",
            "High differentiation",
        ],
    )

    pathological_differentiation = {
        "Low differentiation": 1,
        "Low-to-moderate differentiation": 2,
        "Moderate differentiation": 3,
        "Moderate-to-high differentiation": 4,
        "High differentiation": 5,
    }[differentiation_label]

st.subheader('3. Run prediction')
run_clicked = st.button('Run Prediction', type='primary', use_container_width=True, disabled=bool(missing_models))

if run_clicked:
    errors=[]
    for uploaded,label in [(t2_file,'T2WI'),(t1c_file,'T1C'),(dwi_file,'DWI'),(mask_file,'Tumor mask')]:
        e=validate_file(uploaded,label)
        if e: errors.append(e)
    if errors:
        for e in errors: st.error(e)
        st.stop()

    try:
        with tempfile.TemporaryDirectory(prefix='lscc_web_') as td:
            td=Path(td); input_dir=td/'input'; output_dir=td/'output'; input_dir.mkdir(); output_dir.mkdir()
            t2_path=input_dir/'T2.nii.gz'; t1c_path=input_dir/'T1C.nii.gz'; dwi_path=input_dir/'DWI.nii.gz'; mask_path=input_dir/'mask.nii.gz'
            save_upload(t2_file,t2_path); save_upload(t1c_file,t1c_path); save_upload(dwi_file,dwi_path); save_upload(mask_file,mask_path)

            with st.spinner('Processing MRI, generating habitats, extracting radiomics, and running the four frozen models. This may take several minutes...'):
                result = run_all_models_single_case(
                    t2_path=t2_path,
                    t1c_path=t1c_path,
                    dwi_path=dwi_path,
                    mask_path=mask_path,
                    habitat_model_path=MODEL_PATHS['habitat'],
                    hf_model_path=MODEL_PATHS['hf'],
                    wt_model_path=MODEL_PATHS['wt'],
                    clinical_model_path=MODEL_PATHS['clinical'],
                    combined_model_path=MODEL_PATHS['combined'],
                    type_value=type_value,
                    t_stage=t_stage,
                    mri_report=mri_report,
                    pathological_differentiation=pathological_differentiation,
                    output_root=output_dir,
                )

            probs=result['predicted_probability_of_pathological_cervical_LNM']
            st.success('Prediction completed successfully.')
            st.subheader('Prediction Results')
            cols=st.columns(4)
            names=[('HF radiomics','HF_radiomics'),('WT radiomics','WT_radiomics'),('Clinical','Clinical'),('Combined','Combined')]
            for col,(title,key) in zip(cols,names):
                with col:
                    st.metric(title, f"{probs[key]:.1%}")
                    st.caption(f"0.50 threshold: {class_label(probs[key])}")
            st.caption('Values represent predicted probabilities of pathological cervical lymph node metastasis.')
            result_table=pd.DataFrame({
                'Model':[x[0] for x in names],
                'Probability':[probs[x[1]] for x in names],
                'Classification at 0.50':[class_label(probs[x[1]]) for x in names],
            })
            st.dataframe(result_table.style.format({'Probability':'{:.4f}'}), use_container_width=True, hide_index=True)
            st.download_button('Download prediction results', data=result_table.to_csv(index=False).encode('utf-8-sig'), file_name='LSCC_LNM_prediction.csv', mime='text/csv')
            with st.expander('Input summary'):
                st.write({
                    'Type of laryngeal cancer': cancer_type_label,
                    'Clinical T stage': t_stage_label,
                    'MRI-reported nodal status': mri_label,
                    'Pathological differentiation': differentiation_label,
                })
    except Exception as e:
        st.error('Prediction failed.')
        st.code(str(e))
        with st.expander('Technical details'):
            st.code(traceback.format_exc())

st.divider()
st.caption('Research use only. This tool is not intended to replace clinical judgment or to serve as a standalone diagnostic device.')
