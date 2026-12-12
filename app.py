import streamlit as st
from core.block_logger import append_verified_block, CHAIN_FILE
from core.ebnf_solver import load_constrained_generator, generate_and_verify_math
from core.offline_av import transcribe_offline_audio, analyze_frame_metrics_ephemeral

st.set_page_config(page_title="Deterministic Local AI", layout="wide")
st.title("Deterministic EBNF Math & Zero-Telemetry Local Pipeline")

with st.sidebar:
    st.header("Runtime Controls")
    offline_only = st.checkbox("Strict Air-Gapped Mode (local_files_only)", value=False)
    model_id = st.selectbox(
        "Local Model",
        ["HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen2.5-Math-1.5B-Instruct"],
    )

@st.cache_resource
def get_cached_generator(selected_model: str, is_offline: bool):
    return load_constrained_generator(model_id=selected_model, offline_only=is_offline)

tab_math, tab_av, tab_blocks = st.tabs([
    "1. EBNF Constrained Math",
    "2. Offline Voice & Vision",
    "3. Immutable Block Ledger"
])

with tab_math:
    prompt = st.text_area(
        "Enter mathematical specification:",
        value="Define decay rate r = 0.05, initial state x0 = 100, and step equation x1 = x0 * exp(-r * 2)."
    )
    if st.button("Run Constrained Solver"):
        with st.spinner("Compiling EBNF grammar & verifying with SymPy..."):
            gen = get_cached_generator(model_id, offline_only)
            result = generate_and_verify_math(prompt, gen)
            block = append_verified_block("EBNF_MATH", result, source_ref="LOCAL_SYMPY_KERNEL")
            st.json(result)
            st.success(f"Logged to immutable block: {block['block_hash'][:16]}...")

with tab_av:
    col1, col2 = st.columns(2)
    with col1:
        audio_input = st.audio_input("Local Microphone (RAM-only Whisper)")
        if audio_input:
            transcript = transcribe_offline_audio(audio_input.getvalue())
            block = append_verified_block("OFFLINE_STT", {"transcript": transcript})
            st.write("**Transcript:**", transcript)
    with col2:
        cam_input = st.camera_input("Local Camera (Ephemeral Frame Stats)")
        if cam_input:
            metrics = analyze_frame_metrics_ephemeral(cam_input.getvalue())
            block = append_verified_block("EPHEMERAL_VISION", metrics)
            st.json(metrics)

with tab_blocks:
    if CHAIN_FILE.exists():
        st.code(CHAIN_FILE.read_text(encoding="utf-8"), language="json")
    else:
        st.info("No state blocks recorded yet.")
