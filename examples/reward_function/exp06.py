# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import re
from typing import Dict, List
from datetime import datetime
import os
from typing import Optional
import faulthandler
import ast
import signal
from collections import defaultdict, Counter
from io import StringIO
import contextlib
import multiprocessing
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Union
import requests
from math_verify import parse, verify
import time
import json
REMOTE_URL = "http://10.153.51.195:8080/api/sandbox/execute"

# --- NEW: detect prior-assumption keywords inside <code>...</code> (English only) ---
ASSUMPTION_TERMS_EN = [
    # core “assumption” family
    r"assume", r"assumed", r"assuming", r"assumption", r"assumptions",
    # “suppose” family
    r"suppose", r"supposed", r"supposing",
    # “presuppose” family
    r"presuppose", r"presupposed", r"presupposing", r"presupposition",
    # hypothesis / hypothesize
    r"hypothesize", r"hypothesis", r"hypotheses",
    # postulate / posit
    r"postulate", r"postulated", r"postulating", r"postulation",
    r"posit", r"posited", r"positing",
    # heuristic
    r"heuristic", r"heuristics",
    # WLOG & variants
    r"wlog", r"w\.l\.o\.g", r"without\s+loss\s+of\s+generality",
    # “for simplicity / convenience / exposition”
    r"for\s+simplicity", r"for\s+simplicity(?:’s|'s)\s+sake", r"to\s+simplify", r"simplifying\s+assumption",
    r"for\s+convenience", r"for\s+convenience(?:’s|'s)\s+sake", r"for\s+ease\s+of\s+exposition",
    # “for demonstration” (incl. common misspelling)
    r"for\s+demonstration", r"for\s+demostration",
    # illustrative / toy examples
    r"illustrative\s+example", r"toy\s+example",
]

ASSUMPTION_PATTERN = re.compile(
    r"\b(" + r"|".join(ASSUMPTION_TERMS_EN) + r")\b",
    flags=re.IGNORECASE
)

def contains_prior_assumption_in_code(completion: str) -> bool:
    """
    Return True iff the <code>...</code> region contains words like
    'assume', 'assumption', 'suppose', 'w.l.o.g.', etc.
    Only the code region is inspected; NL text is ignored.
    """
    m = re.search(r"<code>(.*?)</code>", completion, re.DOTALL)
    if not m:
        return False
    code = m.group(1)
    return bool(ASSUMPTION_PATTERN.search(code))


def detect_mode(completion: str) -> str:
    """
    1. <think>...</think>  <code>...</code>, without <answer>
    2. <think>...</think>  <answer>...</answer>, without <code>
    other cases are all invalid
    """
    s = completion.strip()
    code_pattern = r'^<think>.*?</think>\s*<code>.*?</code>\s*$'
    answer_pattern = r'^<think>.*?</think>\s*<answer>.*?</answer>\s*$'

    if '<code>' in s and '<answer>' in s:
        return 'invalid'
    if re.fullmatch(code_pattern, s, re.DOTALL):
        return 'code'
    if re.fullmatch(answer_pattern, s, re.DOTALL):
        return 'nl'
    return 'invalid'

def is_error_output(result) -> bool:
    return isinstance(result, str) and (
        "Traceback" in result
        or "Error" in result
        or "Exception" in result
        or "Failed to" in result
    )

def extract_options(text: str) -> dict:
    # Match patterns like A. xxx, A) xxx, A: xxx, A xxx, etc., supporting multiple options in one line
    # Avoid matching cases like 'AA'
    # Option letters are recognized if they appear alone and are followed by a separator (., :, etc.)
    # Supports both multiple options per line (e.g., A. North, B. South, ...) and one option per line
    # Output format: {"A": "North", ...}
    option_pattern = r"([A-Za-z])\s*[\.．:：\)）、】\]]?\s*([^A-Za-z0-9\n,;，；。]{0,10}[A-Za-z0-9\u4e00-\u9fa5 \-]+)"

    # Find all matches (each option can contain spaces, Chinese characters, digits, hyphens)
    matches = re.findall(option_pattern, text)
    # print(matches) # Uncomment for debugging if needed

    # Clean up trailing punctuation from content
    option_dict = {}
    for label, content in matches:
        label = label.upper()
        content = content.strip(" ,;，；。)")
        # Only add to the dictionary if the content is not empty (to avoid false matches)
        if content:
            option_dict[label] = content

    return option_dict

def loose_match(a, b):
    # Convert both inputs to string, trim spaces, and lowercase
    a = str(a).strip().lower()
    b = str(b).strip().lower()

    # Remove articles ('the', 'a', 'an')
    def remove_articles(s):
        return re.sub(r'\b(the|a|an)\b', '', s).strip()

    a = remove_articles(a)
    b = remove_articles(b)
    # Remove extra whitespace
    a = re.sub(r'\s+', ' ', a).strip()
    b = re.sub(r'\s+', ' ', b).strip()

    # Map common synonyms to standard values
    synonym_map = {
        "yes": "true",
        "no": "false",
        "correct": "true",
        "incorrect": "false",
        "right": "true",
        "wrong": "false"
    }
    a = synonym_map.get(a, a)
    b = synonym_map.get(b, b)

    return a == b

def extract_boxed_answer(completion: str) -> Optional[str]:
    m = re.search(r"<answer>.*?\\boxed\{(.*?)\}.*?</answer>", completion, re.S)
    return m.group(1).strip() if m and m.group(1) else None

###########################
#### Accuracy Reward ######
###########################
def accuracy_reward(exec_result, response, step, solution, QAid, question, root_dir= "/workspace/models/logs", **kwargs):
    """
    """
    # detect output mode(code; nl; invalid)
    mode = detect_mode(response)
    if root_dir is None:
        root_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    current_time = datetime.now().strftime("%d-%H-%M-%S")
    split      = "validation" if step == "validation" else "train"
    step_str   = f"step_{step}" if isinstance(step, int) else f"step_{step}"
    log_root   = os.path.join(root_dir, f"grpo_tools_logs/{split}/accuracy/{step_str}")

    # get options map
    options_map = extract_options(question)

    answer_pred = None
    reward = 0.0
    if mode == "code" and exec_result is not None:
        if not is_error_output(exec_result):
            try:
                if float(verify(parse(exec_result), parse(solution))) > 0:
                    reward = 1.0
            except Exception:
                pass
            
            if loose_match(exec_result, solution):
                reward = 1.0

            # If solution looks like a single letter and is in options_map, check its mapped content
            if (
                isinstance(solution, str)
                and len(solution) == 1
                and solution.upper() in options_map
            ):
                correct_option_content = options_map[solution.upper()]
                if loose_match(exec_result, correct_option_content):
                    reward = 1.0
    elif mode == "nl":
        answer_pred = extract_boxed_answer(response)
        if answer_pred:
            try:
                if float(verify(parse(answer_pred), parse(solution))) > 0:
                    reward = 1.0
            except Exception:
                pass
            if loose_match(answer_pred, solution):
                reward = 1.0

    result_tag = "correct" if reward == 1.0 else "wrong"
    if mode in ("code", "nl"):
        file_prefix = f"{mode}_{result_tag}_accuracy_{current_time}-{QAid}.log"
    else:  # invalid
        file_prefix = f"invalid_accuracy_{current_time}-{QAid}.log"
    acc_log_path = os.path.join(log_root, file_prefix)

    
    should_log = (
            (isinstance(step, str) and step == "validation") or
            (isinstance(step, int) and step % 2 == 0) or
            reward == 1.0
        )
    if should_log:
        os.makedirs(log_root, exist_ok=True)
        with open(acc_log_path, "a", encoding="utf-8") as f:
            f.write(f"\nQAid: {QAid}\n")
            f.write("\ncorrect result\n\n" if reward == 1.0 else "\nwrong result\n\n")
            f.write(f"nl_result: {answer_pred}\n")
            f.write(f"exec_result: {exec_result}\n")
            f.write(f"expected:    {solution}\n")
            f.write(f"question: \n{question}\n")
            f.write(f"response:\n{response}\n")
            f.write("=" * 30 + "\n\n")

    return reward

accuracy_reward.reward_type = "accuracy"

##########################
#### Execution Reward ####
##########################
def execution_reward(
    predict_str, 
    QAid, 
    step, 
    question,
    root_dir="/workspace/models/logs",
    timeout=120
):
    # detect output mode(code; nl; invalid)
    mode = detect_mode(predict_str)

    # CODE EXTRACTION
    def extract_code(completion):
        match = re.search(r"<code>(.*?)</code>", completion, re.DOTALL)
        return match.group(1) if match else None

    current_time = datetime.now().strftime("%d-%H-%M-%S")

    # logs file setting
    if root_dir is None:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    split = "validation" if step == "validation" else "train"
    step_str = f"step_{step}"
    log_root_dir = os.path.join(root_dir, f"grpo_tools_logs/{split}/execution/{step_str}")

    #########################################
    # Natural Language mode or invalid
    if mode != "code":
        if (isinstance(step, str) and step == "validation") or (isinstance(step, int) and step % 2 == 0):
            os.makedirs(log_root_dir, exist_ok=True)
            non_code_mode_log_path = (
                os.path.join(log_root_dir, f"nl_{current_time}-{QAid}.log")
                if mode == "nl"
                else os.path.join(log_root_dir, f"invalid_{current_time}-{QAid}.log")
            )

            with open(non_code_mode_log_path, "a+", encoding="utf-8") as f:
                f.write(f"------------- non code mode: execution reward: default is 0.0\n -------------\n")
                f.write(f"question:\n{question}\n")
                f.write(f"model's response:\n{predict_str}\n")
                f.write(f"\nQAid: {QAid}\n")
                f.write("=" * 30 + " end " + "=" * 30 + "\n\n")

        return (0.0, None)
    #########################################
    code = extract_code(predict_str)
    if code is None:
        extraction_failed_log_path = os.path.join(
            log_root_dir, f"code_extraction_failed_{current_time}-{QAid}.log"
        )
        # code extraction failed
        if (isinstance(step, str) and step == "validation") or (isinstance(step, int) and step % 2 == 0):
            os.makedirs(log_root_dir, exist_ok=True)
            with open(extraction_failed_log_path, "a+", encoding="utf-8") as f:
                f.write(f"------------- code extraction failed: execution reward: 0.0\n -------------\n")
                f.write(f"model's response:\n{predict_str}\n")
                f.write(f"\nQAid: {QAid}\n")
                f.write("=" * 30 + " end " + "=" * 30 + "\n\n")
        return (0.0, None)
    #########################################
    def sandbox_execute(code, timeout, log_path, QAid):
        current_time = datetime.now().strftime("%d-%H-%M-%S")
        payload = {
            "code": code,
            "timeout": timeout,
            "q_aid": QAid or "unknown"
        }
        try:
            resp = requests.post(REMOTE_URL, json=payload, timeout=timeout + 1)
            resp.raise_for_status()
            result_data = resp.json()
            status = result_data.get("status")
            stdout_raw = result_data.get("stdout", "")
            output_raw = stdout_raw
            output = result_data.get("result")
            execution_time = result_data.get("execution_time")
            if status == "success":
                if output is not None:
                    reward = 1.0
                else:
                    m = re.search(r"final_result:?[ \t]*(.+)", stdout_raw)
                    if m:
                        reward = 1.0
                        output = m.group(1)
                    else:
                        reward = 0.0
                        output = "Error: 'final_result' not found, through successful running"
                result = (reward, output)

                # Log success only if
                os.makedirs(log_path, exist_ok=True)
                success_log_path = os.path.join(log_path, f"success_execution_{current_time}-{QAid}.log")
                with open(success_log_path, "a+", encoding="utf-8") as df:
                    df.write("\n" + "=" * 30 + " new Completed Execution " + "=" * 30 + "\n")
                    df.write(f"question: \n{question}\n")
                    df.write(f"response: \n{predict_str}\n")
                    df.write("raw output\n" + output_raw + "\n\n")
                    df.write("generated final result\n" + str(output) + "\n\n")
                    df.write(f"\n\nexecution time : {execution_time}\n")
                    df.write("=" * 30 + " end " + "=" * 30 + "\n\n")
                return result
            else:
                reward = 0.0
                output = result_data.get("error_message") or result_data.get("stderr") or result_data.get("stdout", "")
                output = output.split("\n--- Sys Path")[0].strip()
                result = (reward, output)

                if (isinstance(step, str) and step == "validation") or (isinstance(step, int) and step % 2 == 0):
                    os.makedirs(log_path, exist_ok=True)
                    debug_log_path = os.path.join(log_path, f"bug_exec_{current_time}-{QAid}.log")
                    with open(debug_log_path, "a+", encoding="utf-8") as df:
                        df.write("\n[execution failed]\n")
                        df.write(output + "\n")
                        df.write("=" * 30 + "=" * 30 + "\n\n")
                        df.write(f"question: \n{question}\n")
                        df.write(f"response: \n{predict_str}\n")
                        df.write(f"\n\nexecution time : {execution_time}\n\n")
                        df.write("=" * 30 + " END " + "=" * 30 + "\n\n")
                return result

        except Exception as e:
            if (isinstance(step, str) and step == "validation") or (isinstance(step, int) and step % 2 == 0):
                os.makedirs(log_path, exist_ok=True)
                with open(os.path.join(log_path, f"bug_exec_{current_time}-{QAid}.log"), "a+", encoding="utf-8") as lf:
                    lf.write("\n" + "=" * 30 + f" QAid={QAid} error " + "=" * 30 + "\n")
                    lf.write(f"\n\nsandbox execution reward function failed {e}\n\n")
                    lf.write("code:\n" + code + "\n")
                    lf.write("=" * 30 + "\n\n")
            return (0.0, None)

    final_result = sandbox_execute(code, timeout=timeout, log_path=log_root_dir, QAid=QAid)
    return final_result
    
execution_reward.reward_type = "execution"

### Concurrent Batch Execution Reward

def batch_execution_reward(
    predict_strs, QAids, steps, questions, max_workers=4, root_dir=None
):
    # need to loop n times
    n = len(predict_strs)
    assert len(QAids) == n and len(steps) == n and len(questions) == n

    def task(i):
        return execution_reward(
            predict_str=predict_strs[i],
            QAid=QAids[i],
            step=steps[i],
            question=questions[i],
            root_dir=root_dir,
        )
    results = [None] * n
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(task, i): i for i in range(n)}
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()
    return results

###########################
#### Tool Usage Reward ####
###########################
def tool_usage_reward(
    predict_str: str,
    step,
    QAid,
    root_dir: str = "/workspace/models/logs",
    max_chars: int = 256,
):
    """
    Evaluate a generated completion for proper tool usage.

    The completion must:
    1. import a registered tool module
    2. instantiate a known tool class
    3. call .execute() on that instance

    Returns:
        (tool_usage_reward, multi_tool_reward, code_length_reward)
    """
    start_time = time.time()

    # Detect whether the completion is code (user-provided helper)
    mode = detect_mode(predict_str)

    # Default rewards
    tool_usage_reward = 0.0
    multi_tool_reward = 0.0
    code_length_reward = 0.0

    # Track the set of line numbers that belong to tool-related code
    tool_code_lines = set()

    # ------------------------------------------------------------------
    # Registry of valid tool modules   {module_name: class_name}
    # ------------------------------------------------------------------
    tool_modules = {
        "object_detector":       "Object_Detector_Tool",
        "text_detector":         "Text_Detector_Tool",
        "depth_estimator":       "Depth_Estimator_Tool",
        "segmenter":             "Segmenter_Tool",
        "matcher":               "Matcher_Tool",
        "advanced_detector":     "Advanced_Object_Detector_Tool",
        "orientation_estimator": "Orientation_Estimator_Tool",
    }

    # -------- helpers --------------------------------------------------

    def extract_code(completion: str) -> str:
        """Return the contents inside <code>...</code> tags if present."""
        match = re.search(r"<code>(.*?)</code>", completion, re.DOTALL)
        return match.group(1) if match else completion

    def mark_node_lines(node: ast.AST) -> None:
        """Add all line numbers spanned by an AST node to tool_code_lines."""
        start = node.lineno
        end = getattr(node, "end_lineno", start)
        tool_code_lines.update(range(start, end + 1))

    # -------- logging setup -------------------------------------------

    current_time = datetime.now().strftime("%d-%H-%M-%S")
    split = "validation" if step == "validation" else "train"
    step_str = f"step_{step}"
    log_root_dir = None

    if root_dir and (
        (isinstance(step, str) and step == "validation")
        or (isinstance(step, int) and step % 2 == 0)
    ):
        log_root_dir = os.path.join(
            root_dir, f"grpo_tools_logs/{split}/tools_usage/{step_str}"
        )
        os.makedirs(log_root_dir, exist_ok=True)
        log_path = os.path.join(
            log_root_dir, f"toolusage_log_{current_time}-{QAid}.log"
        )

    # If the completion is not code, short-circuit
    if mode != "code":
        if log_root_dir:
            with open(log_path, "a+") as f:
                f.write(
                    f"\nQAid: {QAid}\n[Mode]: NL / Invalid\n"
                    f"\nCompletion:\n{predict_str}\n"
                    + "=" * 62 + "\n\n"
                )
        return 0.0, 0.0, 0.0

    # ------------------------------------------------------------------
    # Main analysis block
    # ------------------------------------------------------------------
    try:
        code = extract_code(predict_str)
        lines = code.splitlines()
        tree = ast.parse(code, type_comments=True)

        # Tracking sets / maps
        imported_modules = set()      # true module names that were imported
        imported_aliases = set()      # aliases used in 'import ... as ...'
        class_aliases = dict()        # alias   -> canonical class name
        used_tool_classes = set()     # classes instantiated
        executed_tool_classes = set() # classes whose .execute() was called
        var_to_tool_class = dict()    # variable -> class name

        # Walk the AST
        for node in ast.walk(tree):

            # ----------------------------------------------------------
            # 1. import xxx as alias
            # ----------------------------------------------------------
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in tool_modules:
                        imported_modules.add(alias.name)
                        imported_aliases.add(alias.asname or alias.name)
                        mark_node_lines(node)

            # ----------------------------------------------------------
            # 2. from xxx import yyy / * / yyy as alias
            # ----------------------------------------------------------
            elif isinstance(node, ast.ImportFrom) and node.module in tool_modules:
                for alias in node.names:
                    if alias.name == "*":  # wildcard import
                        imported_modules.add(node.module)
                        imported_aliases.add(node.module)
                        mark_node_lines(node)
                    elif alias.name == tool_modules[node.module]:  # class import
                        imported_modules.add(node.module)
                        imported_aliases.add(alias.asname or alias.name)
                        class_aliases[alias.asname or alias.name] = tool_modules[
                            node.module
                        ]
                        mark_node_lines(node)

            # ----------------------------------------------------------
            # 3. variable = ClassName(...)  or  variable = alias.ClassName(...)
            # ----------------------------------------------------------
            elif isinstance(node, ast.Assign):
                call_node = node.value

                # Case 3-a: direct ClassName()
                if isinstance(call_node, ast.Call) and isinstance(
                    call_node.func, ast.Name
                ):
                    class_name = class_aliases.get(
                        call_node.func.id, call_node.func.id
                    )
                    if class_name in tool_modules.values():
                        mark_node_lines(node)
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                var_to_tool_class[target.id] = class_name
                                used_tool_classes.add(class_name)

                # Case 3-b: alias.ClassName()
                elif (
                    isinstance(call_node, ast.Call)
                    and isinstance(call_node.func, ast.Attribute)
                    and isinstance(call_node.func.value, ast.Name)
                ):
                    base_mod = call_node.func.value.id
                    class_name = call_node.func.attr
                    if base_mod in imported_aliases and class_name in tool_modules.values():
                        mark_node_lines(node)
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                var_to_tool_class[target.id] = class_name
                                used_tool_classes.add(class_name)

            # ----------------------------------------------------------
            # 4. variable.execute(...)
            # ----------------------------------------------------------
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "execute"
                and isinstance(node.func.value, ast.Name)
            ):
                var_name = node.func.value.id
                if var_name in var_to_tool_class:
                    executed_tool_classes.add(var_to_tool_class[var_name])
                    # No need to mark lines here; Assign already covered them

        # ------------------------------------------------------------------
        # Reward calculation
        # ------------------------------------------------------------------
        # Tool usage reward: import + instantiate + execute (all satisfied)
        if imported_modules and used_tool_classes.issubset(executed_tool_classes):
            tool_usage_reward = 1.0

        # Code length reward: count characters *not* in tool-related lines
        if tool_usage_reward == 1.0:
            all_lines = set(range(1, len(lines) + 1))
            non_tool_lines = sorted(all_lines - tool_code_lines)
            non_tool_char_len = sum(len(lines[i - 1].strip()) for i in non_tool_lines)
            code_length_reward = min(non_tool_char_len, max_chars) / max_chars
        else:
            non_tool_lines = []
            non_tool_char_len = 0

        # Bonus for using >1 tool (excluding Object_Detector_Tool)
        executed_other_tools = {
            t for t in executed_tool_classes if t != "Object_Detector_Tool"
        }
        # hot 1
        if len(executed_other_tools) >0:
            multi_tool_reward= 0.05

        # ------------------------------------------------------------------
        # Logging
        # ------------------------------------------------------------------
        if log_root_dir:
            elapsed = time.time() - start_time
            with open(log_path, "a+") as f:
                f.write(
                    f"\n[QAid]: {QAid}\n"
                    f"[non_tool_lines]: {non_tool_lines}\n"
                    f"[non_tool_char_len]: {non_tool_char_len}\n"
                    f"[tool_usage_reward]: {tool_usage_reward}\n"
                    f"[multi_tool_reward]: {multi_tool_reward}\n"
                    f"[code_length_reward]: {code_length_reward}\n"
                    f"[executed_tools]: {sorted(executed_tool_classes)}\n"
                    f"[execution_time]: {elapsed:.2f}s\n"
                    f"[original_completion]:\n{predict_str}\n"
                    + "=" * 62 + "\n\n"
                )

    # ----------------------------------------------------------------------
    # Error handling
    # ----------------------------------------------------------------------
    except Exception as e:
        if log_root_dir:
            with open(log_path, "a+") as f:
                f.write(
                    f"\n[QAid]: {QAid}\n[Error]: {repr(e)}\n"
                    f"[Completion]:\n{predict_str}\n"
                    + "=" * 62 + "\n\n"
                )

    return tool_usage_reward, multi_tool_reward, code_length_reward

###############################
#### Thinking Length Reward ###
###############################
def think_length_reward(predict_str, step, QAid, root_dir = "/workspace/models/logs", max_length = 1536):
    # 
    reward = 0.0
    # create timepoints as part of log names
    current_time = datetime.now().strftime("%d-%H-%M-%S")
    # create log file
    if root_dir is None:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    split = "validation" if step == "validation" else "train"
    step_str = f"step_{step}"
    pattern1 = re.compile(r"(?s)\s*<think>.*?</think>\s*<answer>.*?\\boxed\{.*?\}.*?</answer>\s*")
    pattern2 = re.compile(r"(?s)\s*<think>.*?</think>\s*<code>.*?\bfinal_result\b\s*=.*?</code>\s*")

    if not (pattern1.fullmatch(predict_str) or pattern2.fullmatch(predict_str)):
        return reward
        
    think_match = re.search(r"(?s)<think>(.*?)</think>", predict_str)
    if think_match:
        think_text = think_match.group(1).strip()
        think_text_clean = re.sub(r"\s+", "", think_text)
        think_len = len(think_text_clean)
        reward = min(think_len, max_length) / max_length

        if think_len > 800 and (step == "validation" or (isinstance(step, int) and step % 2 == 0)):
            log_root_dir = os.path.join(root_dir, f"grpo_tools_logs/{split}/think_length/{step_str}")
            os.makedirs(log_root_dir, exist_ok=True)
            log_path = os.path.join(log_root_dir, f"long_think_{current_time}-{QAid}.log")
            with open(log_path, "a+") as f:
                f.write(f"--- Long <think> Detected ---\n")
                f.write(f"think length: {think_len}\n")
                f.write(f"response:\n{predict_str}\n\n")
                f.write(f"reward: {reward}\n\n")
    else:
        reward = 0.0

    return reward
##########################
#### diversity reward ####
##########################
def diversity_scaling(
    modes: List[str],
    uid_list: List[str],
    base_scores: List[float],
    min_group_size: int = 2
) -> List[float]:
    """
    对同一 UID 内部：
    1. 先找 base_score 最大的 response,取其 mode 作为该 UID 的代表 mode。
       - 多个并列最大时，保留最小索引(即第一个出现)的 mode。
    2. 只对“代表 mode” 这一类 response 累积 scale:
         0, step, 2*step, …，其中 step = 1 / (cnt-1)
       其余 mode 不惩罚。
    """
    from collections import defaultdict

    # 1. build uid -> posid
    id2pos: dict[str, List[int]] = defaultdict(list)
    for pos, uid in enumerate(uid_list):
        id2pos[uid].append(pos)

    # 2. build uid -> mode
    uid2rep_mode = {}
    for uid, pos_list in id2pos.items():
        if len(pos_list) < min_group_size:
            continue
        best_pos = max(
            pos_list,
            key=lambda p: (base_scores[p], -p) # if same best score then compare pos index
        )
        uid2rep_mode[uid] = modes[best_pos]

    rep_modes = list(uid2rep_mode.values())
    mode_counts = Counter(rep_modes)

    mode_counts_path = "mode_counts.jsonl"
    with open(mode_counts_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(mode_counts), ensure_ascii=False) + "\n")

    scales = [0.0] * len(modes)

    for uid, pos_list in id2pos.items():
        rep_mode = uid2rep_mode.get(uid, None)
        if rep_mode is None:
            continue
        # 
        overlap_cnt = mode_counts[rep_mode] - 1  # disgard itself
        scale_value = overlap_cnt * 0.1 if overlap_cnt > 0 else 0.0
        for p in pos_list:
                scales[p] = scale_value

    return scales  # (1, seq_len)
#######################
#### Format Reward ####
#######################
def format_reward(predict_str, step, QAid, root_dir = "/workspace/models/logs"):
    """Reward function that checks if the completion has a specific format."""
    start_time = time.time()
    # code approach
    pattern_code_loose  = r"(?s)<think>.*?</think>\s*<code>.*?</code>"
    pattern_code_strict = r"(?s)<think>.*?</think>\s*<code>.*?\bfinal_result\b\s*=.*?</code>"
    # nl approach
    pattern_nl_loose    = r"(?s)<think>.*?</think>\s*<answer>.*?</answer>"
    pattern_nl_strict   = r"(?s)<think>.*?</think>\s*<answer>.*?\\boxed\{.*?\}.*?</answer>"

    
    reward = 0.0
    if re.fullmatch(pattern_code_strict, predict_str, re.DOTALL) \
       or re.fullmatch(pattern_nl_strict, predict_str, re.DOTALL):
        reward = 1.0
    elif re.fullmatch(pattern_code_loose, predict_str, re.DOTALL) \
         or re.fullmatch(pattern_nl_loose, predict_str, re.DOTALL):
        reward = 0.5
    else:
        reward = 0.0
    # create timepoints as part of log names
    current_time = datetime.now().strftime("%d-%H-%M-%S")
    # create log file
    if root_dir is None:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    split = "validation" if step == "validation" else "train"
    step_str = f"step_{step}"
    
    if (isinstance(step, str) and step == "validation") or (isinstance(step, int) and step % 2 == 0):
        elapsed_time = time.time() - start_time
        log_root_dir = os.path.join(root_dir, f"grpo_tools_logs/{split}/format/{step_str}")
        os.makedirs(log_root_dir, exist_ok=True)
        format_log_path = os.path.join(log_root_dir, f"format_{current_time}-{QAid}.log")

        with open(format_log_path, "a+") as f:
            f.write(f"--- Completion ---\n")
            f.write(predict_str + "\n")
            f.write(f"reward: {reward}\n\n")
            f.write(f"[execution time] {elapsed_time:.2f}s\n")
    return reward

#############################
# Overall Score Computation #
#############################
def compute_score(
    predict_strs: List[str],
    ground_truths: List[str],
    format_weight: float = 0.2,
    usage_weight: float = 0.1,
    execution_weight: float = 0.2,
    accuracy_weight: float = 0.5,
    nl_accuracy_weight: float = 0.5,
    think_length_weight: float = 0.0,
    code_think_length_weight:float = 0.25,
    step = None,
    QAids = None,
    questions = None,
    root_dir = None,
    index = None,
    diversity_scale = False,
):
    scores = []
    n = len(predict_strs)
    # assert format_weight + usage_weight + execution_weight + accuracy_weight == 1.0, "The sum of weights must be equal to 1.0"
    # assert format_weight + think_length_weight + usage_weight + execution_weight + accuracy_weight == 1.0, "The sum of weights must be equal to 1.0"
    modes = [detect_mode(p) for p in predict_strs]
    
    code_count = sum(m == "code" for m in modes)
    nl_count   = sum(m == "nl" for m in modes)
    invalid_count = sum(m == "invalid" for m in modes)
    code_ratio = code_count / n
    nl_ratio   = nl_count / n
    invalid_ratio = invalid_count / n

    exec_reward = batch_execution_reward(
        predict_strs=predict_strs,
        QAids=QAids,
        steps=[step]*n,
        questions=questions,
        max_workers=8,
        root_dir=root_dir
    )

    base_scores = [0.0] * n
    component_cache = {}
    for i in range(n):
        predict_str  = predict_strs[i]
        ground_truth = ground_truths[i]
        QAid         = QAids[i]
        question     = questions[i]
        mode         = modes[i]
        # NEW: whether code region contains prior-assumption wording
        has_assumption = (mode == "code" and contains_prior_assumption_in_code(predict_str))
        # execution_scores[i]： (reward, exec_output or None)
        exec_score, exec_output = exec_reward[i]

        format_score = format_reward(predict_str, step, QAid, root_dir=root_dir)
        tool_usage_score, multi_tools_usage_score, code_length_reward = tool_usage_reward(predict_str, step, QAid, root_dir=root_dir) # 改
        think_length_score = think_length_reward(predict_str, step, QAid, root_dir=root_dir) # 改

        accuracy_score = accuracy_reward(
            exec_output,
            response=predict_str,
            step=step,
            solution=ground_truth,
            QAid=QAid,
            question=question,
            root_dir=root_dir, 
        )

        # 3. overall
        if mode == "code":
            overall_score = (
                format_weight   * format_score     +
                usage_weight    * tool_usage_score + # disable toolusage  #
                execution_weight * exec_score      +
                think_length_weight * think_length_score +
                accuracy_weight * accuracy_score +
                code_think_length_weight * code_length_reward
            )
        elif mode == "nl":
            overall_score = (
                nl_accuracy_weight * accuracy_score + 
                # think_length_weight * think_length_score +   # 改
                # (1 - nl_accuracy_weight - think_length_weight ) * format_score 
                (1 - nl_accuracy_weight) * format_score
                )
        else:
            overall_score = 0.0
        base_scores[i] = overall_score
        component_cache[i] = (format_score, accuracy_score, tool_usage_score, code_length_reward, think_length_score,
                        multi_tools_usage_score, exec_score, modes[i], has_assumption) # 改
      
    if step != "validation" and diversity_scale:
        scales = diversity_scaling(modes, index, base_scores)
    else:
        scales = [0.0] * n
    ###############
    scores = []
    for i in range(n):
        format_score, accuracy_score, tool_usage_score, \
        code_length_reward, think_length_score, multi_tools_usage_score, exec_score, mode, has_assumption = component_cache[i] # 改
  

        overall_score = base_scores[i] / (1.0 + scales[i])

        # NEW: shrink final reward if prior-assumption detected in code
        if has_assumption:
            overall_score *= 0.8

        scores.append(
            {
                "overall": overall_score,
                "format": format_score,
                "accuracy": accuracy_score,
                "tool_usage": tool_usage_score, # disabled in natural language # 改
                # "multi_tools": multi_tools_usage_score,
                "non_tool_code_len": code_length_reward,  # discarding tool invocation part
                "think_length": think_length_score,
                "execution": exec_score, # disabled in natural language
                "mode": mode,
                "diversity_scale": scales[i],
                "code_ratio": code_ratio,
                "nl_ratio":   nl_ratio,
                "invalid_ratio": invalid_ratio,
                "assumption_penalized": has_assumption,
            }
        )
    return scores