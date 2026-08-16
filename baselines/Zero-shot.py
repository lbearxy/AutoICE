import argparse
import os
import time
import yaml
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from utils import *
from llm_client import *
import logging


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=False, help="Dataset name (without .jsonl extension)", default="FM-BENCH")
    parser.add_argument('--folder', type=str, required=False, default="Zero-shot", help='Folder name to save the results')
    args = parser.parse_args()

    dataset = args.dataset
    folder = args.folder

    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    model_config, global_config = load_config(config_path)
    retries = global_config["retries"]

    dataset_path = f'dataset/{dataset}.jsonl'
    json_data = load_jsonl(dataset_path)

    for number in range(1, len(json_data)+1):
        data = json_data[number-1]
        requirement = data["input"]  

        if not os.path.exists(f'File/{folder}/{dataset}/{number}'):
            os.makedirs(f'File/{folder}/{dataset}/{number}')

        spec_filepath = f'File/{folder}/{dataset}/{number}/zs_spec.c'
        for i in range(retries):
            try:
                llm = ZSLLM(model=model_config['model'], api_base=model_config['api_base'], api_key=model_config['api_key'], temperature=model_config['temperature'], max_tokens=model_config['max_tokens'], logger=logger)
                acsl, _, _ = llm.predict(requirement)
                acsl = address_write_acsl(spec_filepath, acsl)
                break
            except Exception as e:
                if i < retries - 1:
                    logger.info(f"{e}\nwait {(i+1)*2} seconds and try again")
                    time.sleep((i+1)*2)
                else:
                    raise e

        _ , base_pass, _ = verify(spec_filepath, 'frama-c')
        _ , wp_pass, _ = verify(spec_filepath, 'wp')

        logger.info(f'Problem: {number}, Base: {base_pass}, WP: {wp_pass}')


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    main()