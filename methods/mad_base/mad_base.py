import os
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import openai
from tenacity import retry, wait_exponential, stop_after_attempt
from utils.utils import is_multimodal_dataset, prepare_multimodal_content
import torch.nn.functional as F
from methods.utils import handle_retry_error, load_config

# 全局变量
MODEL_PATH = "/data/home/mengzy/meta-llama/Llama-3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16, 
    device_map="auto"
)
model.eval()  # 设置推理模式

class MAD:
    """Base class for MAD-style multi-agent methods."""

    def __init__(self, general_config, method_config_name=None):
        if method_config_name is not None:
            # Get the child class's module path
            child_module_path = os.path.dirname(
                os.path.abspath(self.__class__.__module__.replace(".", "/"))
            )
            self.method_config = load_config(
                os.path.join(
                    child_module_path, "configs", f"{method_config_name}.yaml"
                )
            )

        self.model_api_config = general_config["model_api_config"]
        self.model_name = general_config["model_name"]
        self.model_temperature = general_config["model_temperature"]
        self.model_max_tokens = general_config["model_max_tokens"]
        self.model_timeout = general_config["model_timeout"]
        self.debug = general_config.get("debug", False)

        #newnew new new ，每次初始化都加载一次模型，后续可以改成单例模式或者全局变量
        # self.model_path = general_config.get("model_path")  # Optional local model path
        # self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        # self.model = AutoModelForCausalLM.from_pretrained(
        #     self.model_path,
        #     torch_dtype=torch.float16,
        #     device_map="auto"
        # )
        # self.model.eval()

        # Tracking compute costs
        self.token_stats = {}

        self.memory_bank = {}
        self.tools = {}

    def inference(self, sample):
        """
        sample: data sample (dictionary) to be passed to the MAD framework
        """
        query = sample["query"]
        response = self.call_llm(prompt=query)
        return {"response": response}

    @retry(
        wait=wait_exponential(multiplier=1, min=4, max=10),
        stop=stop_after_attempt(5),
        retry_error_callback=handle_retry_error,
    )
    def call_llm(
        self,
        prompt=None,
        system_prompt=None,
        messages=None,
        model_name=None,
        temperature=None,
        multimodal_content=None,
    ):
        model_name = model_name if model_name is not None else self.model_name
        model_dict = random.choice(self.model_api_config[model_name]["model_list"])
        model_name, model_url, api_key = (
            model_dict["model_name"],
            model_dict["model_url"],
            model_dict["api_key"],
        )

        if messages is None:
            assert (
                prompt is not None or multimodal_content is not None
            ), "'prompt' or 'multimodal_content' must be provided if 'messages' is not provided."

            # Handle multimodal content
            if multimodal_content is not None:
                user_content = multimodal_content
            else:
                user_content = prompt

            if system_prompt is not None:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ]
            else:
                messages = [{"role": "user", "content": user_content}]

        model_temperature = temperature if temperature is not None else self.model_temperature

        request_dict = {
            "model": model_name,
            "messages": messages,
            "max_tokens": self.model_max_tokens,
        }
        if "o1" not in model_name:  # OpenAI's o1 models do not support temperature
            request_dict["temperature"] = model_temperature

        llm = openai.OpenAI(base_url=model_url, api_key=api_key)
        try:
            completion = llm.chat.completions.create(**request_dict)
            response, num_prompt_tokens, num_completion_tokens = (
                completion.choices[0].message.content,
                completion.usage.prompt_tokens,
                completion.usage.completion_tokens,
            )

            # Update token stats on successful call
            if model_name not in self.token_stats:
                self.token_stats[model_name] = {
                    "num_llm_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }

            self.token_stats[model_name]["num_llm_calls"] += 1
            self.token_stats[model_name]["prompt_tokens"] += num_prompt_tokens
            self.token_stats[model_name]["completion_tokens"] += num_completion_tokens

        finally:
            llm.close()  # TODO: Check if this is necessary

        if not isinstance(response, str):
            raise ValueError(f"Invalid response from LLM: {response}")

        return response

    def call_llm_with_hidden(
    self,
    prompt=None,
    system_prompt=None,
    messages=None,
    model_name=None,
    temperature=None,
    multimodal_content=None,
    ):

        model_name = model_name if model_name is not None else self.model_name

        if messages is None:
            assert (
                prompt is not None or multimodal_content is not None
            ), "'prompt' or 'multimodal_content' must be provided if 'messages' is not provided."

            if multimodal_content is not None:
                user_content = multimodal_content
            else:
                user_content = prompt

            if system_prompt is not None:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ]
            else:
                messages = [{"role": "user", "content": user_content}]

        model_temperature = temperature if temperature is not None else self.model_temperature

        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            input_text,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        torch.cuda.empty_cache()

        # ===== 1️⃣ Prefill最后token hidden =====
        last_hidden = outputs.hidden_states[-1][:, -1, :].detach()

        # ===== 2️⃣ Prefill阶段 next-token logits =====
        next_token_logits = outputs.logits[:, -1, :].detach()  # (1, vocab_size)

        # ===== 3️⃣ 生成前K步轨迹 =====
        K = 5  # 你可以改成3或10

        gen_outputs = model.generate(
            **inputs,
            max_new_tokens=K,
            temperature=model_temperature,
            do_sample=False,  # 为了可比较性，建议关闭采样
            return_dict_in_generate=True,
            output_scores=True
        )

        # 每一步的 logits
        # gen_outputs.scores 是 list 长度 K
        # 每个元素 shape: (batch, vocab_size)
        gen_step_logits = torch.stack(gen_outputs.scores, dim=1).detach()
        # shape: (1, K, vocab_size)

        # ===== 完整生成（用于最终response） =====
        full_gen = model.generate(
            **inputs,
            max_new_tokens=self.model_max_tokens,
            temperature=model_temperature,
            do_sample=True
        )

        response = tokenizer.decode(
            full_gen[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        # token统计
        num_prompt_tokens = inputs["input_ids"].shape[1]
        num_completion_tokens = full_gen.shape[1] - num_prompt_tokens

        if model_name not in self.token_stats:
            self.token_stats[model_name] = {
                "num_llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }

        self.token_stats[model_name]["num_llm_calls"] += 1
        self.token_stats[model_name]["prompt_tokens"] += num_prompt_tokens
        self.token_stats[model_name]["completion_tokens"] += num_completion_tokens
        '''last_hidden = prefill 最后一层最后token
        next_token_logits = prefill 阶段预测下一个 token 的分布
        gen_step_logits = 生成前 k 步的 logits 轨迹'''
        return response, last_hidden, next_token_logits, gen_step_logits


    def get_token_stats(self):
        return self.token_stats

    def prepare_sample_content(self, sample):
        """Prepare content from sample, handling both text and multimodal data"""
        if is_multimodal_dataset(sample):
            multimodal_content = prepare_multimodal_content(sample)
            return None, multimodal_content  # prompt=None, multimodal_content=multimodal_content
        else:
            return sample["query"], None  # prompt=sample["query"], multimodal_content=None

    def optimizing(self, val_data):
        """
        For methods that requires validation data such as GPTSwarm and ADAS
        """
        pass

    def retrieve_memory(self):
        pass

    def update_memory(self):
        pass

    def get_tool(self):
        pass
