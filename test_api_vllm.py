from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

resp = client.chat.completions.create(
    model="/data/home/mengzy/meta-llama/Llama-3-8B-Instruct",
    messages=[{"role":"user","content":"hello"}]
)

print(resp.choices[0].message.content)
'''export no_proxy=127.0.0.1,localhost
你现在访问 127.0.0.1:8000 的请求：
❌ 没有直接访问本地 vLLM
❌ 而是被代理（proxy）转发到了 172.16.171.25:7890
代理服务器不知道 127.0.0.1 是谁 于是返回 502
'''