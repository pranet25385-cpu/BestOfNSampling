import torch
from transformers import AutoTokenizer
from model_utils.prm_model import PRM_MODEL
from model_utils.io_utils import prepare_input, prepare_batch_input_for_model, derive_step_rewards

def last_step_rewards(device, model, tokenizer, question, answers):
    all_scores = []

    with torch.inference_mode():
        for i in range(len(answers)):

            datas = [
                {
                    "problem": question,
                    "response": answers[i]
                }
            ]

            processed_data = [
                prepare_input(
                    d["problem"],
                    d["response"],
                    tokenizer=tokenizer,
                    step_token="\n"
                )
                for d in datas
            ]

            input_ids, steps, reward_flags = zip(*processed_data)

            input_ids, attention_mask, reward_flags = prepare_batch_input_for_model(
                input_ids,
                reward_flags,
                tokenizer.pad_token_id
            )

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            reward_flags = reward_flags.to(device)

            _, _, rewards = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_probs=True,
                use_cache=False
            )

            step_rewards = derive_step_rewards(rewards, reward_flags)

            all_scores.append(step_rewards[0][-1])

            del input_ids, attention_mask, reward_flags
            del rewards, step_rewards

            torch.cuda.empty_cache()

    return all_scores
