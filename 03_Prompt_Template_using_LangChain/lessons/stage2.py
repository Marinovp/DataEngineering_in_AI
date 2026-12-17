from langchain_core.prompts import ChatPromptTemplate

chat = ChatPromptTemplate.from_messages(
    [("system", "You are a helpful {subject} tutor."), ("human", "Explain {topic}")]
)

messages = chat.format_messages(subject="Python", topic="lists")

for message in messages:
    print(f"[{message.type}] {message.content}")
