import pytest
import torch

from opendm.data.transforms import ChatTokenization


class TextProcessor:
    """One token per character, with a distinct model turn marker."""

    def convert_tokens_to_ids(self, token):
        return 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, *, add_generation_prompt=False, **kwargs):
        text = messages[0]["content"][0]["text"]
        if add_generation_prompt:
            text += "<start_of_turn>model\n"
        ids = torch.tensor([self.encode(text)])
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "token_type_ids": torch.zeros_like(ids),
            "pixel_values": torch.empty(0),
        }


@pytest.mark.parametrize("prompt", ["pick up the cube", "pick up the cube " * 20])
def test_generation_prompt_survives_shortening(prompt):
    processor = TextProcessor()
    transform = ChatTokenization(processor, max_length=96, add_state=False)
    result = transform({"prompt": prompt, "images": []})
    ids = result["input_ids"][0]
    assert len(ids) <= 96
    assert processor.decode(ids.tolist()).endswith("<start_of_turn>model\n")
