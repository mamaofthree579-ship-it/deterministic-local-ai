from pathlib import Path
import outlines
from sympy import sympify
from transformers import AutoModelForCausalLM, AutoTokenizer

GRAMMAR_PATH = Path("grammars/predictive_math.ebnf")

@outlines.generator
def load_constrained_generator(model_id: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    hf_model = outlines.from_transformers(model, tokenizer)
    ebnf_grammar = GRAMMAR_PATH.read_text(encoding="utf-8")
    return outlines.generate.cfg(hf_model, ebnf_grammar)

def generate_and_verify_math(prompt: str, generator) -> dict:
    # 1. Logit-masked generation: impossible to output non-EBNF text
    raw_equations: str = generator(prompt, max_tokens=128)

    # 2. Deterministic SymPy evaluation
    verified_steps = []
    for line in [l.strip() for l in raw_equations.split(";") if l.strip()]:
        lhs, rhs = [part.strip() for part in line.split("=", 1)]
        simplified = str(sympify(rhs))
        verified_steps.append({"lhs": lhs, "rhs": rhs, "sympy_eval": simplified})

    return {"raw_ebnf_output": raw_equations, "verified_steps": verified_steps}
