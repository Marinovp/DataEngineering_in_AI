"""This is a simple example of using the PromptTemplate class from the langchain_core.prompts module.
The PromptTemplate class allows you to create a prompt template with placeholders that can be filled in with
values at runtime. This is useful for creating dynamic prompts that can be customized based on user input
or other variables. In this example, we create a prompt template that asks for a joke about
 a specific subject, and we fill in the placeholders with values for the adjective and subject of the joke.
"""

from langchain_core.prompts import PromptTemplate

template = """Tell me a {adjective} joke about {subject}."""
prompt = PromptTemplate.from_template(template=template)

print(prompt.format(adjective="funny", subject="SQL"))
print(prompt.input_variables)
