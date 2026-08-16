import os
import random
import argparse
import time
import math
import json
import numpy as np
from utils import *
from llm_client import *
import multiprocessing
import time


def create_imperative_code(code_filepath, requirement, retries, model_config):
    for i in range(retries):
        try:
            code_llm = CodeLLM(model=model_config['model'], api_base=model_config['api_base'], api_key=model_config['api_key'], temperature=model_config['temperature'], max_tokens=model_config['max_tokens'], logger=logger)
            code, prompt_tokens, completion_tokens = code_llm.predict(requirement)
            code = address_write_code(code_filepath, code)
            logger.info(f'processed code:\n{code_filepath}\n{code}\n')
            return code, prompt_tokens, completion_tokens
        except Exception as e:
            if i < retries - 1:
                print(f"{e}\nwait {(i+1)*2} seconds and try again")
                time.sleep((i+1)*2)
            else:
                raise e


def create_specification_code(spec_filepath, requirement, code, retries, model_config):
    for i in range(retries):
        try:
            spec_llm = SpecLLM(model=model_config['model'], api_base=model_config['api_base'], api_key=model_config['api_key'], temperature=model_config['temperature'], max_tokens=model_config['max_tokens'], logger=logger)
            acsl, prompt_tokens, completion_tokens = spec_llm.predict(requirement, code)
            acsl = address_write_acsl(spec_filepath, acsl)
            logger.info(f'processed ACSL:\n{spec_filepath}\n{acsl}\n')
            return acsl, prompt_tokens, completion_tokens
        except Exception as e:
            if i < retries - 1:
                print(f"{e}\nwait {(i+1)*2} seconds and try again")
                time.sleep((i+1)*2)
            else:
                raise e


def create_initial_individual(args):
    i, dataset, number, folder, requirement, retries, model_config = args
    
    logger.info(f'### Creating individual {i+1}')
    prompt_tokens_total, completion_tokens_total = 0, 0

    code_filepath = f'File/{folder}/{dataset}/{number}/AutoICE_initial_{i+1}_code.c'
    imperative_code, prompt_tokens, completion_tokens = create_imperative_code(code_filepath, requirement, retries, model_config)
    prompt_tokens_total += prompt_tokens
    completion_tokens_total += completion_tokens
    
    spec_filepath = f'File/{folder}/{dataset}/{number}/AutoICE_initial_{i+1}_spec.c'
    full_code, prompt_tokens, completion_tokens = create_specification_code(spec_filepath, requirement, imperative_code, retries, model_config)
    prompt_tokens_total += prompt_tokens
    completion_tokens_total += completion_tokens

    base_info, base_pass, _ = verify(spec_filepath, 'frama-c')
    wp_info, wp_pass, wp_ratio = verify(spec_filepath, 'wp')

    individual = {
        'filepath': spec_filepath,
        'full_code': full_code,
        'base_info': base_info,
        'wp_info': wp_info,
        'base_pass': base_pass,
        'wp_pass': wp_pass,
        'wp_ratio': wp_ratio,
        'fitness': base_pass + wp_ratio
    }

    logger.info(f'Individual {i+1}: {spec_filepath}, base_pass: {base_pass}, wp_pass: {wp_pass}, fitness: {individual["fitness"]}\n')
    output_log(log_queue)

    if individual['fitness'] == 2:
        return individual, True, prompt_tokens_total, completion_tokens_total
    return individual, False, prompt_tokens_total, completion_tokens_total


def select_parents(population):
    selected = []
    fitness_values = [ind['fitness'] for ind in population]
    
    pop_copy = population.copy()
    fitness_values_copy = fitness_values.copy()

    for _ in range(2):
        exp_values = [np.exp(fitness) for fitness in fitness_values_copy]
        probabilities = [exp_value / sum(exp_values) for exp_value in exp_values]

        idx = random.choices(range(len(pop_copy)), weights=probabilities)[0]
        selected.append(pop_copy[idx])

        pop_copy.pop(idx)
        fitness_values_copy.pop(idx)
        
    return selected[0], selected[1]


def crossover(requirement, parent1, parent2, spec_filepath, retries, model_config):
    for i in range(retries):
        try:
            crossover_llm = CrossoverLLM(model=model_config['model'], api_base=model_config['api_base'], api_key=model_config['api_key'], temperature=model_config['temperature'], max_tokens=model_config['max_tokens'], logger=logger)
            updated_code, prompt_tokens, completion_tokens = crossover_llm.predict(requirement, parent1, parent2)  
            updated_code = address_write_acsl(spec_filepath, updated_code)
            logger.info(f'processed child code:\n{spec_filepath}\n{updated_code}\n')                  
            break
        except Exception as e:
            if i < retries - 1:
                print(f"{e}\nwait {(i+1)*2} seconds and try again")
                time.sleep((i+1)*2)
            else:
                raise e

    base_info, base_pass, _ = verify(spec_filepath, 'frama-c')
    wp_info, wp_pass, wp_ratio = verify(spec_filepath, 'wp')

    child = {
        'filepath': spec_filepath,
        'full_code': updated_code,
        'base_info': base_info,
        'base_pass': base_pass,
        'wp_info': wp_info,
        'wp_pass': wp_pass,
        'wp_ratio': wp_ratio,
        'fitness': base_pass + wp_ratio
    }
    return child, prompt_tokens, completion_tokens


def mutate(requirement, child, retries, model_config, mutate_type):
    spec_filepath = child['filepath'].replace('child', 'mutated')
    
    for i in range(retries):
        try:
            if mutate_type == 'aggressive':
                mutation_llm = AggreMutationLLM(model=model_config['model'], api_base=model_config['api_base'], api_key=model_config['api_key'], temperature=model_config['temperature'], max_tokens=model_config['max_tokens'], logger=logger)
            else:
                mutation_llm = MutationLLM(model=model_config['model'], api_base=model_config['api_base'], api_key=model_config['api_key'], temperature=model_config['temperature'], max_tokens=model_config['max_tokens'], logger=logger)
            mutated_code, prompt_tokens, completion_tokens = mutation_llm.predict(requirement, child)
            mutated_code = address_write_acsl(spec_filepath, mutated_code)
            logger.info(f'processed mutated code:\n{spec_filepath}\n{mutated_code}\n')
            break
        except Exception as e:
            if i < retries - 1:
                print(f"{e}\nwait {(i+1)*2} seconds and try again")
                time.sleep((i+1)*2)
            else:
                raise e

    base_info, base_pass, _ = verify(spec_filepath, 'frama-c')
    wp_info, wp_pass, wp_ratio = verify(spec_filepath, 'wp')

    child = {
        'filepath': spec_filepath,
        'full_code': mutated_code,
        'base_info': base_info,
        'base_pass': base_pass,
        'wp_info': wp_info,
        'wp_pass': wp_pass,
        'wp_ratio': wp_ratio,
        'fitness': base_pass + wp_ratio
    }
    return child, prompt_tokens, completion_tokens


def create_individual(args):
    requirement, parent1, parent2, dataset, number, folder, generation, identifier, retries, mutate_rate, mutate_type, model_config = args

    logger.info(f'\n#### Creating child from parents:\n{parent1["filepath"]}, fitness: {parent1["fitness"]}\n{parent2["filepath"]}, fitness: {parent2["fitness"]}\n')

    prompt_tokens_total, completion_tokens_total = 0, 0

    spec_filepath = f'File/{folder}/{dataset}/{number}/AutoICE_child_{generation}_{identifier}.c'
    child, prompt_tokens, completion_tokens = crossover(requirement, parent1, parent2, spec_filepath, retries, model_config)
    prompt_tokens_total += prompt_tokens
    completion_tokens_total += completion_tokens

    logger.info(f'\nparent1:{parent1["filepath"]}, fitness: {parent1["fitness"]}')
    logger.info(f'parent2:{parent2["filepath"]}, fitness: {parent2["fitness"]}')
    logger.info(f'child:{child["filepath"]}, fitness: {child["fitness"]}\n')

    if child['fitness'] == 2:
        output_log(log_queue)
        return child, True, 1, prompt_tokens_total, completion_tokens_total

    if mutate_type == 'aggressive' or (mutate_type == 'normal' and random.random() < mutate_rate):
        logger.info(f'#### Mutating child: {child["filepath"]}...\nmutate_type: {mutate_type}\n')

        mutated_child, prompt_tokens, completion_tokens = mutate(requirement, child, retries, model_config, mutate_type)
        prompt_tokens_total += prompt_tokens
        completion_tokens_total += completion_tokens 

        logger.info(f'After mutation:')
        logger.info(f'mutated_child:{mutated_child["filepath"]}, base_pass: {mutated_child["base_pass"]}, wp_pass: {mutated_child["wp_pass"]}, fitness: {mutated_child["fitness"]}')
        
        output_log(log_queue)
        if mutated_child['fitness'] == 2:
            return mutated_child, True, 2, prompt_tokens_total, completion_tokens_total
        return mutated_child, False, 2, prompt_tokens_total, completion_tokens_total

    output_log(log_queue)
    return child, False, 1, prompt_tokens_total, completion_tokens_total


def main(args):
    dataset = args.dataset
    folder = args.folder
    init_population_size = args.init_population_size
    elitism_num = args.elitism_num
    population_size = elitism_num + math.ceil((init_population_size - elitism_num) / 2) * 2
    logger.info(f'init_population_size: {init_population_size}, elitism_num: {elitism_num}, population_size: {population_size}\n')
    mutate_rate = args.mutate_rate
    max_generations = args.max_generations
    moniter_rounds = args.moniter_rounds
    max_llm_calls = args.max_llm_calls

    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
    model_config, global_config = load_config(config_path)
    retries = global_config["retries"]

    dataset_path = f'dataset/{dataset}.jsonl'
    json_data = load_jsonl(dataset_path)

    for number in range(1, len(json_data)+1):
        logger.info(f'\n# Processing Problem {number} from dataset {dataset}...\n')
        output_log(log_queue)

        results = {}
        llm_calls_total, prompt_tokens_total, completion_tokens_total = 0, 0, 0
        start_time = time.time()

        data = json_data[number-1]
        requirement = data["input"]

        if not os.path.exists(f'File/{folder}/{dataset}/{number}'):
            os.makedirs(f'File/{folder}/{dataset}/{number}')

        flag = False

        # Initialize population
        population = []
        tasks = [
            (i, dataset, number, folder, requirement, retries, model_config) 
            for i in range(init_population_size)
        ]
        logger.info('\n## Creating initial population..\n')
        output_log(log_queue)
        with multiprocessing.Pool(processes=init_population_size) as pool:
            for ind, found, prompt_tokens, completion_tokens in pool.imap_unordered(create_initial_individual, tasks):
                llm_calls_total += 2
                prompt_tokens_total += prompt_tokens
                completion_tokens_total += completion_tokens
                population.append(ind)

                if found or llm_calls_total >= max_llm_calls:
                    flag = True
                    if found:
                        best_individual = ind
                    else:
                        best_individual = max(population, key=lambda ind: ind['fitness'])
                    end_time = time.time()
                    results[llm_calls_total] = {
                        'cur_filepath': ind['filepath'],
                        'filepath': best_individual['filepath'],
                        'base_pass': best_individual['base_pass'],
                        'wp_pass': best_individual['wp_pass'],
                        'time': end_time - start_time,
                        'llm_calls': llm_calls_total,
                        'prompt_tokens': prompt_tokens_total,
                        'completion_tokens': completion_tokens_total,
                        'total_tokens': prompt_tokens_total + completion_tokens_total
                    }                                  
                    pool.terminate() 
                    pool.join()  
                    break
                else:
                    best_individual = max(population, key=lambda ind: ind['fitness'])
                    end_time = time.time()
                    results[llm_calls_total] = {
                        'cur_filepath': ind['filepath'],
                        'filepath': best_individual['filepath'],
                        'base_pass': best_individual['base_pass'],
                        'wp_pass': best_individual['wp_pass'],
                        'time': end_time - start_time,
                        'llm_calls': llm_calls_total,
                        'prompt_tokens': prompt_tokens_total,
                        'completion_tokens': completion_tokens_total,
                        'total_tokens': prompt_tokens_total + completion_tokens_total
                    }                  

        logger.info(f'Initial population created.\n')
        output_log(log_queue)

        # Evolutionary iteration
        gen_inds = []
        for generation in range(1, max_generations + 1):
            if flag:
                break

            logger.info(f'\n## Generation {generation}:\n')
            logger.info(f'Current population:\n')
            for ind in population:
                logger.info(f'{ind["filepath"]}, base_pass: {ind["base_pass"]}, wp_pass: {ind["wp_pass"]}, fitness: {ind["fitness"]}')

            if any(ind['fitness'] > 0 for ind in population):  # Retain a certain number of elites in the new population
                new_population = sorted(population, key=lambda ind: ind['fitness'], reverse=True)[:elitism_num]
            else:
                new_population = []
            logger.info(f'\n### {len(new_population)} Elites retained:\n')
            for ind in new_population:
                logger.info(f'{ind["filepath"]}, base_pass: {ind["base_pass"]}, wp_pass: {ind["wp_pass"]}, fitness: {ind["fitness"]}')
            output_log(log_queue)

            mutate_type = 'normal'
            logger.info('### Mutation type')
            if len(gen_inds) >= moniter_rounds:
                recent_gen_inds = gen_inds[-moniter_rounds:]
                has_nonzero_fitness = any(ind['fitness'] != 0 for inds in recent_gen_inds for ind in inds)
                if not has_nonzero_fitness:
                    mutate_type = 'aggressive'
                logger.info(f'Generated individuals\' fitness in last {moniter_rounds} generations:')
                for idx, inds in enumerate(recent_gen_inds):
                    fitness_values = [ind['fitness'] for ind in inds]
                    logger.info(f'Generation {generation - moniter_rounds + idx}: {fitness_values}')
            logger.info(f'Mutation type for this generation: {mutate_type}\n')
            output_log(log_queue)

            tasks = []
            identifier = 1
            needed_individuals = population_size - len(new_population)
            logger.info(f'### Creating {needed_individuals} new individuals through crossover and mutation...\n')
            while len(tasks) < needed_individuals:
                parent1, parent2 = select_parents(population)
                logger.info(f'\nSelected parents for crossover:\n{parent1["filepath"]}, fitness: {parent1["fitness"]}\n{parent2["filepath"]}, fitness: {parent2["fitness"]}\n')
                if len(tasks) + 1 == needed_individuals:
                    if random.random() < 0.5:
                        tasks.append((
                            requirement, parent1, parent2, dataset, number, folder, generation, identifier, retries, mutate_rate, mutate_type, model_config
                        ))
                    else:
                        tasks.append((
                            requirement, parent2, parent1, dataset, number, folder, generation, identifier, retries, mutate_rate, mutate_type, model_config
                        ))
                else:
                    tasks.append((
                        requirement, parent1, parent2, dataset, number, folder, generation, identifier, retries, mutate_rate, mutate_type, model_config
                    ))
                    tasks.append((
                        requirement, parent2, parent1, dataset, number, folder, generation, identifier + 1, retries, mutate_rate, mutate_type, model_config
                    ))
                    identifier += 2
            output_log(log_queue)

            inds = []
            with multiprocessing.Pool(processes=needed_individuals) as pool:
                for ind, found, call_count, prompt_tokens, completion_tokens in pool.imap_unordered(create_individual, tasks):
                    llm_calls_total += call_count 
                    prompt_tokens_total += prompt_tokens
                    completion_tokens_total += completion_tokens
                    new_population.append(ind)
                    inds.append(ind)

                    if found or llm_calls_total >= max_llm_calls:
                        flag = True
                        if found:
                            best_individual = ind
                        else:
                            best_individual = max(population, key=lambda ind: ind['fitness'])
                        end_time = time.time()
                        results[llm_calls_total] = {
                            'cur_filepath': ind['filepath'],
                            'filepath': best_individual['filepath'],
                            'base_pass': best_individual['base_pass'],
                            'wp_pass': best_individual['wp_pass'],
                            'time': end_time - start_time,
                            'llm_calls': llm_calls_total,
                            'prompt_tokens': prompt_tokens_total,
                            'completion_tokens': completion_tokens_total,
                            'total_tokens': prompt_tokens_total + completion_tokens_total
                        }                                    
                        pool.terminate() 
                        pool.join()  
                        break
                    else:
                        best_individual = max(population, key=lambda ind: ind['fitness'])
                        end_time = time.time()
                        results[llm_calls_total] = {
                            'cur_filepath': ind['filepath'],
                            'filepath': best_individual['filepath'],
                            'base_pass': best_individual['base_pass'],
                            'wp_pass': best_individual['wp_pass'],
                            'time': end_time - start_time,
                            'llm_calls': llm_calls_total,
                            'prompt_tokens': prompt_tokens_total,
                            'completion_tokens': completion_tokens_total,
                            'total_tokens': prompt_tokens_total + completion_tokens_total
                        }              
            gen_inds.append(inds)
            population = new_population

        end_time = time.time()

        if not flag:
            best_individual = max(population, key=lambda ind: ind['fitness'])
        
        logger.info(f'\nTime taken for Problem {number}: {end_time - start_time} seconds')
        logger.info(f'Best individual:{best_individual["filepath"]}, {best_individual["base_pass"]}, {best_individual["wp_pass"]}, {best_individual["fitness"]}')
        output_log(log_queue)

        with open(f'results/{folder}/{dataset}/{number}_result.json', 'w') as jsonfile:
            json.dump(results, jsonfile, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=False, help="Dataset name (without .jsonl extension)", default="FM-BENCH")
    parser.add_argument('--folder', type=str, required=False, default="AutoICE", help='Folder name to save the results')
    parser.add_argument('--init_population_size', type=int, required=False, default=5)
    parser.add_argument('--elitism_num', type=int, required=False, default=2)
    parser.add_argument('--mutate_rate', type=float, required=False, default=0.5)
    parser.add_argument('--max_generations', type=int, required=False, default=5)
    parser.add_argument('--moniter_rounds', type=int, required=False, default=2)
    parser.add_argument('--max_llm_calls', type=int, required=False, default=30)
    args = parser.parse_args()

    if not os.path.exists(f'results/{args.folder}/{args.dataset}'):
        os.makedirs(f'results/{args.folder}/{args.dataset}')
    if not os.path.exists(f'logs/{args.folder}'):
        os.makedirs(f'logs/{args.folder}')

    log_queue = multiprocessing.Queue()
    log_filename = f'logs/{args.folder}/{args.dataset}.log'
    listener = multiprocessing.Process(target=listener_process, args=(log_queue, listener_configurer, log_filename))
    listener.start()
    logger = setup_worker_logger(log_queue)

    main(args)

    log_queue.put(None)
    listener.join()