import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract_boxed import extract_boxed_solution
from transformers import AutoTokenizer
from model_utils.prm_model import PRM_MODEL
from model_utils.io_utils import prepare_input, prepare_batch_input_for_model, derive_step_rewards
from rewards import last_step_rewards
import torch

def nsampledanswers(prompt, model, tokenizer):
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
        max_new_tokens=2600,
        do_sample=True,
        num_return_sequences = 16,
        temperature=0.7,
        top_p=None,
        top_k=None
    )
    input_length = model_inputs.input_ids.shape[1]
    generated_ids = [output_ids[input_length:] for output_ids in generated_ids]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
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
        device_map="auto",
        use_kernels=False
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    prm_model_path = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"

    tokenizer2 = AutoTokenizer.from_pretrained(
        prm_model_path,
        trust_remote_code=True
    )

    model2 = PRM_MODEL.from_pretrained(
        prm_model_path,
        device_map={"": "cuda:0"},
        use_kernels=False
    ).eval()
    
    df = pd.read_json("Questions/questions.json")

    for index,problem in enumerate(df['problem']):
        answers = nsampledanswers(problem, model, tokenizer)
        for i in range(len(answers)):
            if r"\boxed{" not in answers[i]:
                answers[i] = getboxedanswer(answers[i],model,tokenizer)
        laststepscores = last_step_rewards(device,model2,tokenizer2,problem,answers)
        df2 = pd.DataFrame({'sno':[i for i in range(16)], 'answer':answers, 'finalanswer':[extract_boxed_solution(answer) for answer in answers], 'laststepreward':laststepscores})
        df2.to_json(f"Nsampled/Problems/problem{index}.json", orient='records', indent=4)
        