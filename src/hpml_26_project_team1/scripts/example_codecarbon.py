# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import LLM, EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from codecarbon import EmissionTracker
import torch
import pandas as pd


def create_parser():
    parser = FlexibleArgumentParser()
    # Add engine args
    EngineArgs.add_cli_args(parser)
    parser.set_defaults(model="facebook/opt-125m")
    # Add sampling params
    sampling_group = parser.add_argument_group("Sampling parameters")
    sampling_group.add_argument("--max-tokens", type=int)
    sampling_group.add_argument("--temperature", type=float)
    sampling_group.add_argument("--top-p", type=float)
    sampling_group.add_argument("--top-k", type=int)

    return parser

def setup_cc_monitor():
    monitor = EmissionTracker(project_name="sample_script")
    return monitor


def main(args: dict):
    # Pop arguments not used by LLM
    max_tokens = args.pop("max_tokens")
    temperature = args.pop("temperature")
    top_p = args.pop("top_p")
    top_k = args.pop("top_k")

    # Create an LLM
    llm = LLM(**args)

    # Create a sampling params object
    sampling_params = llm.get_default_sampling_params()
    if max_tokens is not None:
        sampling_params.max_tokens = max_tokens
    if temperature is not None:
        sampling_params.temperature = temperature
    if top_p is not None:
        sampling_params.top_p = top_p
    if top_k is not None:
        sampling_params.top_k = top_k

    monitor = setup_zues_monitor()

    # Generate texts from the prompts. The output is a list of RequestOutput
    # objects that contain the prompt, generated text, and other information.
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    steps = []
    monitor.start()
    for prompt in prompts:
        monitor.begin_window("step")
        _ = llm.generate(prompt, sampling_params)
        result = monitor.end_window("step")
        steps.append(result)
    emissions = monitor.stop()
    
    # Print Energy consumption
    print("-" * 50)
    df = pd.read_csv("emissions.csv")
    print(df[['project_name', 'duration', 'emissions', 'energy_consumed']].tail())
    avg_time = sum(map(lambda m: m.time, steps)) / len(steps)
    avg_co2 = emissions / len(steps)
    print(f"One step took {avg_time} s and {avg_co2} KG of CO2 per prompt.")
    print("-" * 50)


if __name__ == "__main__":
    parser = create_parser()
    args: dict = vars(parser.parse_args())
    main(args)