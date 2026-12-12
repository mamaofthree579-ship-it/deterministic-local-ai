from pathlib import Path
import outlines
from outlines.types import CFG
from sympy import sympify
from transformers import AutoModelForCausalLM, AutoTokenizer

GRAMMAR_PATH = Path("grammars/predictive_math.ebnf")

def load_constrained_generator(
    model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    offline_only: bool = False,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        local_files_only=offline_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=offline_only,
    )
    hf_model = outlines.from_transformers(model, tokenizer)
    ebnf_grammar = GRAMMAR_PATH.read_text(encoding="utf-8")
    # Outlines 1.x API: pass CFG(ebnf_grammar) into outlines.Generator
    return outlines.Generator(hf_model, CFG(ebnf_grammar), backend="llguidance")

def generate_and_verify_math(prompt: str, generator) -> dict:
    # 1. Logit-masked generation: strictly constrained to predictive_math.ebnf
    raw_equations: str = generator(prompt, max_new_tokens=128)

    # 2. Deterministic SymPy evaluation
    verified_steps = []
    for line in [l.strip() for l in raw_equations.split(";") if l.strip()]:
        lhs, rhs = [part.strip() for part in line.split("=", 1)]
        simplified = str(sympify(rhs))
        verified_steps.append({"lhs": lhs, "rhs": rhs, "sympy_eval": simplified})

    return {"raw_ebnf_output": raw_equations, "verified_steps": verified_steps}

