import json
import yaml
import re
import os
import multiprocessing
import logging
import logging.handlers
from collections import defaultdict
import subprocess


def load_config(config_path):
    with open(config_path, 'r') as f:
        config =  yaml.safe_load(f)
    model_config = config["llm"]
    global_config = config["global"]
    return model_config, global_config


def load_jsonl(file_path):
    data = []
    with open(file_path, 'r') as file:
        for line in file:
            json_obj = json.loads(line)
            data.append(json_obj)
    return data


def address_write_code(filepath, code):
    if "</think>" in code:
        code = code.split("</think>", 1)[1].strip()
        
    pattern = r"```c\s+(.*?)\s+```"  
    matches = re.findall(pattern, code, re.DOTALL) 
    if matches:
        code = matches[-1]

    pattern = r"```\s+(.*?)\s+```"  
    matches = re.findall(pattern, code, re.DOTALL) 
    if matches:
        code = matches[-1]
       
    with open(filepath, "w") as f: 
        f.write(code)

    return code
    

def address_write_acsl(filepath, acsl):
    if "</think>" in acsl:
        acsl = acsl.split("</think>", 1)[1].strip()

    pattern = r"```c\s+(.*?)\s+```"  
    matches = re.findall(pattern, acsl, re.DOTALL)  
    if matches:
        acsl = matches[-1]

    pattern = r"```acsl\s+(.*?)\s+```"  
    matches = re.findall(pattern, acsl, re.DOTALL) 
    if matches:
        acsl = matches[-1]

    pattern = r"```markdown\s+(.*?)\s+```"  
    matches = re.findall(pattern, acsl, re.DOTALL) 
    if matches:
        acsl = matches[-1]

    pattern = r"```\s+(.*?)\s+```"  
    matches = re.findall(pattern, acsl, re.DOTALL) 
    if matches:
        acsl = matches[-1]

    with open(filepath, "w") as f:  
        f.write(acsl)

    return acsl


def run_command(command):
    res = subprocess.run(
        command.split(),
        capture_output=True,
        text=True,
        encoding="cp437"
    )
    return res.stdout


def verify(filepath, verify_type, prover='alt-ergo'):
    if verify_type == 'frama-c':
        cmd = f"frama-c {filepath}"
    elif verify_type == 'wp':
        cmd = f"frama-c -wp {filepath} -wp-prover {prover}"

    output = run_command(cmd)

    # print(f"\n{verify_type} verification output:\n{output}\n")

    if 'Frama-C aborted' in output or 'User Error' in output:
        return output, 0, 0

    if verify_type == 'wp':
        if 'No goal generated' in output:
            return output, 0, 0
        elif 'Proved goals' in output:
            match = re.search(r"Proved\s+goals\s*:\s*(\d+)\s*/\s*(\d+)", output)
            if match:
                num_proved = int(match.group(1))
                num_total = int(match.group(2))
                if num_proved != num_total:
                    return output, 0, num_proved / num_total
                else:
                    return output, 1, 1
    return output, 1, None


def listener_configurer(log_filename):
    root = logging.getLogger()
    h = logging.FileHandler(log_filename)
    # f = logging.Formatter('%(asctime)s - %(processName)s - %(message)s')
    f = logging.Formatter('%(message)s')
    h.setFormatter(f)
    root.addHandler(h)
 

def listener_process(queue, configurer, log_filename):
    configurer(log_filename)

    logger = logging.getLogger()
    logs_by_process = defaultdict(list)

    while True:
        record = queue.get()
        if record is None:
            break
            
        if getattr(record, "finished", False):
            process_name = record.processName

            for r in logs_by_process[process_name]:
                logger.handle(r)

            del logs_by_process[process_name]
            continue

        logs_by_process[record.processName].append(record)


def setup_worker_logger(log_queue):
    queue_handler = logging.handlers.QueueHandler(log_queue)
    logger = logging.getLogger()
    logger.addHandler(queue_handler)
    logger.setLevel(logging.INFO)
    return logger


def output_log(log_queue):
    end_record = logging.LogRecord(
        name="",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="",
        args=(),
        exc_info=None
    )
    end_record.finished = True
    end_record.processName = multiprocessing.current_process().name
    log_queue.put(end_record)
