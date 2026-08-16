import openai
import random
import time
from typing import Dict, Any


class LLMBase:
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=api_base
        )
        self.model = model
        self.logger = logger
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call_api(self, messages):
        start_time = time.time()

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        elapsed = time.time() - start_time
        prompt_tokens = response.usage.prompt_tokens if response.usage else None
        completion_tokens = response.usage.completion_tokens if response.usage else None
        total_tokens = response.usage.total_tokens if response.usage else None
        self.logger.info(f"""
LLM_CALL:
    "model": {self.model},
    "latency": {elapsed}s,
    "prompt_tokens": {prompt_tokens},
    "completion_tokens": {completion_tokens},
    "total_tokens": {total_tokens},
    "messages": {messages},
    "response": {response.choices[0].message.content}
""")
        return response.choices[0].message.content, prompt_tokens, completion_tokens


class ZSLLM(LLMBase):
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        super().__init__(model, api_base, api_key, temperature, max_tokens, logger)

        prompts = [
"""
Translate the given requirement into ACSL syntax. 
""",
"""
Model the given requirement written in natural language using ACSL.
""",
"""
Express the requirement using ACSL.
""",
"""
Model the given requirement written in natural language into ACSL.
""",
"""
Translate the given requirement into ACSL's syntax and semantics.
"""
        ]
        
        self.system_prompt = f"""
{random.choice(prompts)}

You only need to return the ACSL formal specification with the code without explanation. 
"""

    def predict(self, requirement: str) -> str:
        user_prompt = f"""
# Requirement
{requirement}
"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        self.logger.info("\n-----------ZSLLM calling API--------------")
        return self._call_api(messages)


class CodeLLM(LLMBase):
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        super().__init__(model, api_base, api_key, temperature, max_tokens, logger)

        think_instructs = [
            "Directly solve the problem step by step. ",
            "First, extract the concepts and principles involved in solving the problem. Then solve the problem step by step according to the concepts and principles. "
        ]

        self.system_prompt = f"""
You are a skilled C programmer. 

Your task is to model the given requirement written in natural language into C program. 

{random.choice(think_instructs)} 

You only need to return the C program without the ACSL formal specification and explanation.
"""

    def predict(self, requirement: str) -> str:
        user_prompt= f"""
# Requirement
{requirement}
"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        self.logger.info("\n-----------CodeLLM calling API--------------")
        return self._call_api(messages)


class SpecLLM(LLMBase):
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        super().__init__(model, api_base, api_key, temperature, max_tokens, logger)
        
        think_instructs = [
            "Directly solve the problem step by step. ",
            "First, extract the concepts and principles involved in solving the problem. Then solve the problem step by step according to the concepts and principles. "
        ]

        self.system_prompt = f"""
You are an expert in ACSL formal specification. 

Your task is to write ACSL specification for the given C program ensuring its correctness. The requirement written in natural language is provided.

{random.choice(think_instructs)}

You only need to return the completed ACSL formal specification together with C program without explanation.
"""

    def predict(self, requirement: str, code: str) -> str:
        user_prompt = f"""
# Requirement
{requirement}

# C Program:
{code}
"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        self.logger.info("\n-----------SpecLLM calling API--------------")
        return self._call_api(messages)

class CrossoverLLM(LLMBase):
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        super().__init__(model, api_base, api_key, temperature, max_tokens, logger)

        self.system_prompt = f"""
You are an expert in C code optimization and formal verification with ACSL. 

The requirement written in natural language is provided. Below are two individuals implemented based on this requirement, parent1 and parent2, each with the following attributes:
    - full_code: C code with ACSL-annotations
    - base_info: Frama-C verification report without WP plugin
    - base_pass: Whether the base Frama-C verification passed
    - wp_info: Frama-C verification report with WP plugin
    - wp_pass: Whether the WP-based verification passed
    
Your task is to analyze parent1 and parent2 comparatively, focusing on:
    - Consistency between the full_code and requirement, especially the precondition and postcondition.
    - ACSL annotation completeness and correctness
    - Reasons for the success or failure of base and WP verification
    - Overall code robustness and specification adherence
    
Then, propose a refined full_code of parent1 that:
    - Incorporates strengths from parent2 (e.g., better annotations, verified constructs)
    - Addresses weaknesses in parent1 identified via Frama-C reports
    - Enhances fitness by improving verification outcomes
    - Maintains functional correctness and clarity
    
You only need to return the refined full_code of parent1 without explanation.
"""

    def predict(self, requirement: str, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> str:
        user_prompt = f"""
# Requirement
{requirement}

# Parent1
## full_code
{parent1['full_code']}
## base_info
{parent1['base_info']}
## base_pass
{parent1['base_pass']}
## wp_info
{parent1['wp_info']}
## wp_pass
{parent1['wp_pass']}

# Parent2:
## full_code
{parent2['full_code']}
## base_info
{parent2['base_info']}
## base_pass
{parent2['base_pass']}
## wp_info
{parent2['wp_info']}
## wp_pass
{parent2['wp_pass']}
"""
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]    

        self.logger.info("\n-----------CrossoverLLM calling API--------------")
        return self._call_api(messages)


class MutationLLM(LLMBase):
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        super().__init__(model, api_base, api_key, temperature, max_tokens, logger)

        prompts = [
"""
You can only complete the mutation operation by modifying the precondition and postcondition of the full_code.
""",
"""
You can only complete the mutation operation by adding missing potential clauses to the full_code, e.g., axiomatic, logic, axiom, lemma, and predicate.
"""
        ]
        
        self.system_prompt = f"""
You are an expert in C code optimization and formal verification with ACSL.

The requirement written in natural language is provided. Below is an individual implemented based on this requirement, with the following attributes:
    - full_code: C code with ACSL annotations
    - base_info: Frama-C verification report without WP plugin
    - base_pass: Whether the base Frama-C verification passed
    - wp_info: Frama-C verification report with WP plugin
    - wp_pass: Whether the WP-based verification passed
    
Analyze the provided full_code with its verification reports. Your goal is to generate an improved mutated version, focusing on:
    - Consistency between the full_code and requirement
    - ACSL Annotations: Check completeness, correctness, and consistency with code behavior
    - Verification Gaps: Identify why base_pass or wp_pass failed (if applicable)
    - Code Logic: Review for potential bugs, inefficiencies, or specification mismatches

{random.choice(prompts)}

Propose a refined full_code of the individual that:
    - Ensure all Frama-C verification warnings are addressed
    - Maintain functional correctness and code clarity
    
You only need to return the refined full_code of the individual without explanation.
"""
    
    def predict(self, requirement: str, individual: Dict[str, Any]) -> str:
        user_prompt = f"""
# Requirement
{requirement}

# Individual
## full_code
{individual['full_code']}
## base_info
{individual['base_info']}
## base_pass
{individual['base_pass']}
## wp_info
{individual['wp_info']}
## wp_pass
{individual['wp_pass']}
"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        self.logger.info("\n-----------MutationLLM calling API--------------")
        return self._call_api(messages)


class AggreMutationLLM(LLMBase):
    def __init__(self, model, api_base, api_key, temperature, max_tokens, logger):
        super().__init__(model, api_base, api_key, temperature, max_tokens, logger)
        
        self.system_prompt = f"""
You are an expert in C code optimization and formal verification with ACSL.

The requirement written in natural language is provided. Below is an individual implemented based on this requirement, with the following attributes:
    - full_code: C code with ACSL annotations
    - base_pass: Whether the base Frama-C verification passed
    - wp_pass: Whether the WP-based verification passed
    
Analyze the provided full_code. Your goal is to generate an improved mutated version, focusing on:
    - Consistency between the full_code and requirement
    - ACSL Annotations: Check completeness, correctness, and consistency with code behavior
    - Verification Gaps: Identify why base_pass or wp_pass failed (if applicable)
    - Code Logic: Review for potential bugs, inefficiencies, or specification mismatches

You can only complete the mutation operation by adding missing potential clauses to the full_code, e.g., axiomatic, logic, axiom, lemma, and predicate.

Propose a refined full_code of the individual that:
    - Ensure the base Frama-C verification and WP-based verification are both passed
    - Maintain functional correctness and code clarity
    
You only need to return the refined full_code of the individual without explanation.
"""
    
    def predict(self, requirement: str, individual: Dict[str, Any]) -> str:
        user_prompt = f"""
# Requirement
{requirement}

# Individual
## full_code
{individual['full_code']}
## base_pass
{individual['base_pass']}
## wp_pass
{individual['wp_pass']}
"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        self.logger.info("\n-----------AggreMutationLLM calling API--------------")
        return self._call_api(messages)