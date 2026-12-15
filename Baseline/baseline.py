import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract_boxed import extract_boxed_solution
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

def greedy_decodedanswer(prompt):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=2048,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response

def getboxedanswer(prompt,model,tokenizer):
    messages = [
            {"role": "system", "content": r"""Find the final answer and put it inside \boxed{}.
            Example : User: Question: solve $2x + 4 = 10. 
            To solve $2x + 4 = 10$, subtract $4$ from both sides to get $2x = 6$. Dividing by $2$ yields $x = 3$.
            Assistant: To solve $2x + 4 = 10$, subtract $4$ from both sides to get $2x = 6$. Dividing by $2$ yields $x = \boxed{3}$.
            """},
            {"role": "user", "content": prompt}
        ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=2600,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None
        )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response

if __name__ == "__main__":
    with open("systemprompt.txt",'r') as file:
        SYSTEM_PROMPT = file.read()
    
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        use_kernels=False
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    df = pd.read_json("Questions/questions.json")
    answers, finalanswers = [],[]
    for problem in df["problem"]:
        ans = greedy_decodedanswer(problem)
        if r"\boxed{" not in ans:
            ans = getboxedanswer(ans,model,tokenizer)
        finalans = extract_boxed_solution(ans)
        normalisedans = normalize_answer(finalans)
        answers.append(ans)
        finalanswers.append(finalans)
    ansdf = pd.DataFrame({"answer":answers, "finalanswer":finalanswers})
    ansdf.to_json("Baseline/baselineanswers.json", orient='records', indent=4)

    