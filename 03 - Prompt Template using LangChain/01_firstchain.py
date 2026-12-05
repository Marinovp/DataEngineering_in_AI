import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# api_key = os.getenv("OPENAI_API_KEY")

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful translation assistant, you translate text from {input_language} to {output_language}.",
        ),
        ("human", "{text}"),
    ],
)

## THe temperature parameter controls the randomness of the model's output.
## A higher temperature (e.g., 0.7) will make the output more diverse and creative,
## while a lower temperature (e.g., 0.2) will make it more focused and deterministic.

## The model can be changed to any other model available in the OpenAI API, such as "gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo", etc.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
chain = prompt | llm

##### Check what messages are being sent to the LLM
# print(
#     prompt.invoke(
#         {
#             "input_language": "English",
#             "output_language": "Spanish",
#             "text": "Hello, how are you?",
#         }
#     )
# )


response = chain.invoke(
    {
        "input_language": "English",
        "output_language": "Spanish",
        "text": "Hello, how are you?",
    }
)

print("\n Translate Text:", response.content)
