"""NameBot: a pretend model for the exercises. You don't need to edit this file.

Ask it "What is my name?" and it looks for "Marino" in the messages it was sent.
- It can see "Marino"    -> "Your name is Marino."
- It can't see "Marino"  -> "I don't know your name."
- Any other message      -> "OK."

So its answer shows you what the memory sent to the model. No API calls, no cost.
"""

from langchain_core.language_models.chat_models import SimpleChatModel


class NameBot(SimpleChatModel):
    @property
    def _llm_type(self):
        return "name-bot"

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        if "my name?" not in messages[-1].content:
            return "OK."
        for message in messages:
            if "Marino" in message.content:
                return "Your name is Marino."
        return "I don't know your name."
