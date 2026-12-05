from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"input": "I loved The Avenger's movie", "output": "Positive"},
    {"input": "I hated The Avenger's movie", "output": "Negative"},
    {"input": "I love the courses provider by DE Academy", "output": "Positive"},
    {"input": "I didnt like the last season of Game of Thrones", "output": "Negative"},
    {"input": "The food at the restaurant was terrible", "output": "Negative"},
]

example_template = """
Input: {input}
Output: {output}
"""

example_prompt = PromptTemplate(
    input_variables=["input", "output"],
    template=example_template,
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Classify the sentiment of the following movie reviews as Positive or Negative.",
    suffix="Input: {user_input}\nOutput:",
    input_variables=["user_input"],
    example_separator="\n\n",
)

formatted_prompt = few_shot_prompt.format(
    user_input="This lecture was very informative and engaging."
)

print(formatted_prompt)
