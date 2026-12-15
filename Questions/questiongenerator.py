import pandas as pd
import re
import sympy as sp
from sympy.parsing.latex import parse_latex

def normalize_answer(answer):
    answer = answer.strip()
    answer = answer.replace(r"\(", "").replace(r"\)", "")
    answer = answer.replace(r"\[", "").replace(r"\]", "")
    answer = answer.replace(r"$","").strip()
    answer = re.sub(r'\\(?=\d)', '', answer)

    expr = parse_latex(answer)

    expr = sp.simplify(expr)
    return sp.srepr(expr)

if __name__ == "__main__":
    df = pd.read_json("hf://datasets/HuggingFaceH4/MATH-500/test.jsonl", lines=True)
    filtered = df[df['level']<=3]
    final_list = filtered.sample(20, random_state=42)
    newdf = pd.DataFrame({"sno":[i for i in range(20)], "problem":final_list['problem'], "ans":final_list['answer']})
    newdf.to_json("Questions/questions.json", orient='records', indent=4)
            