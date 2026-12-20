"""
Chat template for base models that ship without one (e.g. Manacá-1B-base).

A base model only continues text; SFT needs a fixed frame so it can tell the
instruction from the answer. This is the Alpaca-PT layout Manacá's own instruct
version uses. The <s> ... </s> pair matters: </s> is how the model learns to stop.
Models that already have a template (the Tucanos) are left untouched.
"""

ALPACA_PT = (
    "{{ bos_token }}Abaixo está uma instrução que descreve uma tarefa. "
    "Escreva uma resposta que atenda adequadamente ao pedido.\n\n"
    "### Instrução:\n{{ messages[0]['content'] }}\n\n### Resposta:\n"
    "{% if messages|length > 1 %}{{ messages[1]['content'] }}{{ eos_token }}{% endif %}"
)


def ensure_chat_template(tok):
    """Give `tok` the Alpaca-PT template if it has none. Single-turn only."""
    if not tok.chat_template:
        tok.chat_template = ALPACA_PT
        print("tokenizer has no chat template - using Alpaca-PT", flush=True)
    return tok
