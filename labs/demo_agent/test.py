# 初始化 React Agent

from labs.demo_agent.agent import ReactAgent


agent = ReactAgent(api_key="your_api_key")

# 测试简单查询（无需工具）
response = agent.run("你好，请自我介绍", max_iterations=1)
print("简单查询：", response)


# 测试需要工具的查询
response = agent.run("美国最近一次阅兵的原因有哪些？", max_iterations=3, verbose=True)
print("\n" + "="*50)
print("最终答案：", response)