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

basedf = pd.read_json("Baseline/baselineanswers.json")
baselineanswers = list(basedf['finalanswer'].astype(str).apply(normalize_answer))

answerdf = pd.read_json("Questions/questions.json")
answers = list(answerdf['ans'].astype(str).apply(normalize_answer))


sampledanswers = []


for i in range(20):
    df = pd.read_json(f"Nsampled/Problems/problem{i}.json")
    newdf = df.groupby(df['finalanswer'].astype(str).apply(normalize_answer))
    groups = list(newdf['laststepreward'].sum().items())
    sampledanswers.append(max(groups, key=lambda x: x[1])[0])


greedyscore = 0
sampledscore = 0


for i in range(20):
    greedyscore+=(baselineanswers[i] == answers[i])
    sampledscore+=(sampledanswers[i] == answers[i])

print("Greedy Accuracy is: ", greedyscore/20)
print("Sampled Accuracy is: ", sampledscore/20)