from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

model = OllamaLLM(model="gpt-oss:latest")

template = """
Your a author for S1000D and you need to make DMC code
Here are the system code: {System_code}
Here are the subsystem Code: {subsystem_code}
Based on the Description of each :{definition}
Give the System and sysbsytem code"""


prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model 

chain.invoke({System_code})