from langchain_core.prompts import PromptTemplate

jinja2_template = """
    You are analyzing customer Support tickets. Here are the last 4 tickets:
    {% for ticket in tickets%}
    Ticket #{{loop.index}}:{{ticket.text}}
    Status: {{ticket.status}}
    {% endfor %}

    Base on this history, analyse this new ticket `{{new_ticket}}`.
"""

prompt = PromptTemplate.from_template(jinja2_template, template_format="jinja2")

ticket_history = [
    {"text": "My internet is not working", "status": "resolved"},
    {"text": "I can't log in to my account", "status": "pending"},
    {"text": "I have a question about my billing", "status": "in progress"},
    {"text": "I was charged twice for my subscription", "status": "open"},
]

result = prompt.format(
    tickets=ticket_history, new_ticket="I cant access my account, please help me"
)
print(result)
