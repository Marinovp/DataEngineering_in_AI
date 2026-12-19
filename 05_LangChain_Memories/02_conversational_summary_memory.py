import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)


summary = SummarizationMiddleware(
    model=llm,
    trigger=("messages", 4),
    keep=("messages", 2),
)

agent = create_agent(model=llm, checkpointer=InMemorySaver(), middleware=[summary])
config = {"configurable": {"thread_id": "demo"}}

agent.invoke({"messages": "I love learnig new coding languages at DEA"}, config=config)
agent.invoke(
    {"messages": "I am currently learning LangChain because Im interesete in GenAI"},
    config=config,
)
response = agent.invoke(
    {
        "messages": "I am eager to learn LangGraph and create agents after I complete LangChain"
    },
    config=config,
)

print("\n" + "=" * 50)
print("What is stored in memory")
for message in response["messages"]:
    print(f"{message.type}: {message.content}")
