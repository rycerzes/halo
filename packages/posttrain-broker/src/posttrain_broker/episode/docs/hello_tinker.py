# ruff: noqa: T201  (an example script for the agent: printing is its output)
"""Hello, Tinker: every API call a training script needs, on a toy example unrelated to your task.

Teaches the model one fact with a single supervised step, saves a checkpoint you could pass to `dev_eval` or
`submit`, and samples from it. Run it to check the setup: python3 hello_tinker.py
It is not a training recipe: one example and one step teach almost nothing.
"""

import numpy as np
from tinker import types
from tuft import BASE_MODEL, service_client

service = service_client()
training = service.create_lora_training_client(base_model=BASE_MODEL, rank=8)  # a new training run
tokenizer = training.get_tokenizer()


def render(question: str) -> list[int]:
    """The prompt exactly as the grader renders it: one user turn, generation prompt on, thinking off."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


# One supervised (cross-entropy) example: loss only on the answer tokens.
prompt = render("What colour is the toy duck?")
answer = tokenizer.encode("<answer>yellow</answer>", add_special_tokens=False) + [tokenizer.eos_token_id]
tokens = prompt + answer
datum = types.Datum(
    model_input=types.ModelInput.from_ints(tokens[:-1]),  # inputs: every token but the last
    loss_fn_inputs={
        "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),  # next tokens
        "weights": types.TensorData.from_numpy(
            np.asarray([0.0] * (len(prompt) - 1) + [1.0] * len(answer), dtype=np.float32)
        ),
    },
)
result = training.forward_backward([datum], loss_fn="cross_entropy").result()
training.optim_step(types.AdamParams(learning_rate=1e-4)).result()
print("loss outputs:", list(result.loss_fn_outputs[0]))

# Save: a state to resume training from later, and sampler weights to evaluate, sample or submit.
state = training.save_state(name="hello").result().path
sampler_path = training.save_weights_for_sampler(name="hello").result().path
print("state =", state)
print("sampler =", sampler_path)  # pass this to `dev_eval` or `submit`

# Sample from the saved weights.
sampler = service.create_sampling_client(model_path=sampler_path)
params = types.SamplingParams(max_tokens=32, temperature=0.0, stop=[tokenizer.eos_token])
out = sampler.sample(prompt=types.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params).result()
print("sample:", tokenizer.decode(out.sequences[0].tokens, skip_special_tokens=True))
