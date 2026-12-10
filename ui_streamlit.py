import traceback
from datetime import datetime

import streamlit as st

from runner import run_pipeline


st.set_page_config(page_title="TorchEsegeta Runner", layout="centered")

st.title("TorchEsegeta")
st.caption("Basic UI to execute the existing pipeline with a selected config.")

with st.form("run_form"):
    config_path = st.text_input("Config JSON path", value="cfg_Misc_Seg_2d.json")
    tag = st.text_input("Run tag", value=f"ui_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    target = st.text_input("Target ids (comma separated)", value="")
    output_path = st.text_input("Output path override (optional)", value="")
    checkpoint = st.text_input("Checkpoint path (optional)", value="")
    multi_process = st.checkbox("Use multi-process wrapper", value=False)
    submitted = st.form_submit_button("Run")

if submitted:
    try:
        with st.spinner("Running pipeline..."):
            run_pipeline(
                config_path=config_path,
                tag=tag,
                target=target or None,
                output_path=output_path or None,
                checkpoint=checkpoint or None,
                multi_process=multi_process,
            )
        st.success("Run completed. Check configured output folder and Log/*.log files.")
    except Exception as exc:
        st.error(f"Run failed: {exc}")
        st.code(traceback.format_exc(), language="text")
