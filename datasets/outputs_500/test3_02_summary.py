import json
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import re
MODEL_PATH = "/data/home/mengzy/Qwen/Qwen3-14B"
TENSOR_PARALLEL_SIZE = 2


# def extract_boxed_json(raw_text):
   
#     start_marker = '//boxed{'
#     try:
#         start_pos = raw_text.find(start_marker)
#         if start_pos == -1:
#             return {"error": "Delimiter //boxed{ not found in the output."}
        
#         json_start_pos = start_pos + len(start_marker)
#         brace_level = 1
#         for i in range(json_start_pos, len(raw_text)):
#             char = raw_text[i]
#             if char == '{':
#                 brace_level += 1
#             elif char == '}':
#                 brace_level -= 1
            
#             if brace_level == 0:
#                 json_str = raw_text[json_start_pos : i + 1]
#                 try:
#                     return json.loads(json_str)
#                 except json.JSONDecodeError as e:
#                     return {"error": f"Failed to decode JSON: {e}", "json_string": json_str}
#         return {"error": "Could not find the matching closing brace."}
#     except Exception as e:
#         return {"error": f"Unexpected error: {e}"}

def extract_logical_steps(summary_text):
    try:
        # 匹配 //boxed{ ... }
        match = re.search(r'//boxed\s*(\{.*\})', summary_text, re.DOTALL)
        if not match:
            return []

        json_str = match.group(1)

        data = json.loads(json_str)

        return data.get("logical_steps", [])

    except Exception as e:
        print("Parse error:", e)
        return []
    
def generate_summary(question, cot):
    prompt = f"""You are a specialized AI expert in analyzing solutions. Your task is to first provide a step-by-step analysis of a solution, and then, based on your analysis, generate a final JSON output that is concise, direct, and method-focused.
      ### REQUIRED OUTPUT STRUCTURE:
      Your response MUST have two distinct parts in the following order:

      **Part 1: Analysis & Thinking Process**
      - Start this section with the heading `### Analysis`.
      - Briefly explain your reasoning as you deconstruct the provided solution. This is your "scratchpad".

      **Part 2: Final JSON Output**
      - After your analysis, provide the final JSON output enclosed in `//boxed{{}}`.
      - This part must contain *only* the `//boxed{{...}}` block and nothing else.

      ### CONTENT RULES FOR THE FINAL JSON:
      1.  **Step Count**: The JSON must contain **strictly 3 to 5 logical steps**.
      2.  **Output Style**:
          - **Use direct, active verb phrases.** Start each description with a verb (e.g., "Calculate", "Identify", "Apply").
          - **DO NOT use narrative phrasing** like "The author identifies..." or "The solution then calculates...".
      3.  **Abstraction Level**:
          - Be abstract about numbers and variables, but **be specific about the methodology**.
          - **BAD (Too Vague):** "Use a formula to get the result."
          - **BAD (Too Concrete):** "Calculate 1/3 + 1/6 = 1/2."
          - **GOOD (Balanced):** "Combine the individual rates to find the total work rate."

      ### JSON STRUCTURE SPECIFICATION:
      - The root object must have one key: `"logical_steps"`.
      - The value of `"logical_steps"` must be a list (`[]`) of step objects.
      - Each step object (`{{}}`) must contain two keys:
        - `"step_title"`: A short title for the step (e.g., "Step 1: Combine Rates"). Use `null` if not applicable.
        - `"step_description"`: A concise summary of the action, following all rules above.

      ### EXAMPLE OF THE COMPLETE TWO-PART OUTPUT:
      **Input Solution**: "Pipe A fills a tank in 3 hours, so its rate is 1/3 tank/hr. Pipe B fills it in 6 hours, so its rate is 1/6 tank/hr. Together, their rate is 1/3 + 1/6 = 1/2 tank/hr. Therefore, the time to fill the tank together is the reciprocal of the rate, which is 1 / (1/2) = 2 hours."
      **Your Required Output**:
      ### Analysis
      The solution addresses a classic work-rate problem.
      1.  First, it calculates the individual rate for each pipe.
      2.  Second, it sums these rates to get a combined rate.
      3.  Finally, it converts the combined rate back into total time.
      The logic is broken down into three clear, abstract steps.

      //boxed{{
        "logical_steps": [
          {{
            "step_title": "Step 1: Determine Individual Rates",
            "step_description": "Determine the individual work rate of each component based on the time taken."
          }},
          {{
            "step_title": "Step 2: Combine Rates",
            "step_description": "Combine the individual rates to find the total system work rate."
          }},
          {{
            "step_title": "Step 3: Calculate Total Time",
            "step_description": "Calculate the total time by taking the reciprocal of the combined work rate."
          }}
        ]
      }}

      ---

      ### YOUR TASK:

      **Math Problem**:
      {question}

      **Chain-of-Thought Solution to Analyze**:
      {cot}

      ---

      ### !!! CRITICAL REQUIREMENTS RECAP !!!
      Before generating the final JSON, ensure your output strictly adheres to these constraints:
      1.  **Strictly 3-5 Steps**: Consolidate or expand if necessary to fit this range.
      2.  **Verb-First Phrasing**: Descriptions MUST start with an action verb (e.g., "Calculate...", "Derive..."). DO NOT use "The solution..." or "Step 1...".
      3.  **Abstract Methodology**: Describe the *method*, NOT the specific numbers.
      4.  **Format**: The final JSON must be valid and enclosed in `//boxed{{...}}`.

      """
     
    messages = [
        {"role": "user", "content": prompt}
    ]

    chat_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
    )

    outputs = llm.generate([chat_prompt], sampling_params)
    raw_text = outputs[0].outputs[0].text.strip()
    return raw_text



if __name__ == "__main__":
    # ========= 加载模型 =========
    print("Loading model...")

    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True
    )

    sampling_params = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=2048)
    input_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/test3_outputs_gsm8k.jsonl"
    output_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/test3_outputs_gsm8k_summary.jsonl"

    print("Start processing...")

    with open(input_file, "r") as fin, open(output_file, "a") as fout:

        for idx, line in enumerate(fin):
            data = json.loads(line)

            question = data["query"]

            print(f"\n===== SAMPLE {idx} CONFIG 0 =====")
            summary0 = generate_summary(question, data["config_0_reasoning"])

            print(f"\n===== SAMPLE {idx} CONFIG 1 =====")
            summary1 = generate_summary(question, data["config_1_reasoning"])

            result = {
                "query": question,

                # "config_0_reasoning": data["config_0_reasoning"],
                "config_0_summary": summary0,

                # "config_1_reasoning": data["config_1_reasoning"],
                "config_1_summary": summary1
            }

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            fout.flush()   # 每生成一条立刻保存

    print("Finished!")


    # ========= 单条测试数据 =========
    # sample = {
    #     "query": "In the circle with center Q, radii AQ and BQ form a right angle. The two smaller regions are tangent semicircles. The radius of the circle with center Q is 14 inches. What is the radius of the smaller semicircle?",
    #     "config_0_reasoning": "Let the radius of the smaller semicircle be r. Then the diameter of the circle with center Q is 2r + 2√(14² − r²). Since the diameter is 28, solve the equation and obtain r = 7.",
    #     "config_1_reasoning": "Let r be the radius of the smaller semicircle. The diameter of the larger circle is 28. Since the semicircle diameter is 2r, we write 2r + 14 = 28, giving r = 7/2."
    # }

    # question = sample["query"]

    # print("\n===== CONFIG 0 =====")
    # summary0 = generate_summary(question, sample["config_0_reasoning"])
    # print(summary0)

    # print("\n===== CONFIG 1 =====")
    # summary1 = generate_summary(question, sample["config_1_reasoning"])
    # print(summary1)