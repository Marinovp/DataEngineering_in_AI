from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

chat_template = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="You are a sarcastic and witty assistant. You must roast the user's requests"
        ),
        HumanMessage(content="{user_input}"),
    ]
)

message = chat_template.format_messages(user_input="What is the weather like in Rome")
print(message)
