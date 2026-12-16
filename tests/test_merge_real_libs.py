"""Real-library check of the LoRA merge on a tiny random Qwen3 model (CPU, a few seconds).

Skipped when torch, peft, transformers or sentence-transformers are not installed. It guards the failure
seen on Kaggle: a model saved with its adapter was scored like the zero-shot one after reloading.

Run: pytest tests/test_merge_real_libs.py
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")
pytest.importorskip("sentence_transformers")

from peft import LoraConfig, TaskType  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model  # noqa: E402

from src.train.finetune import load_trained_model, merge_lora_into_fresh, merged_state_dict  # noqa: E402

TEXTS = ["w1 w2 w3", "w4 w5", "w7 w8 w9 w10"]


@pytest.fixture
def base_dir(tmp_path):
    words = ["<pad>", "<unk>"] + [f"w{i}" for i in range(60)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>")
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
    folder = tmp_path / "base"
    Qwen3Model(cfg).save_pretrained(folder)
    fast.save_pretrained(folder)
    return folder


def _tuned_model(base_dir):
    model = SentenceTransformer(str(base_dir), device="cpu")
    zero_shot = model.encode(TEXTS, normalize_embeddings=True)
    model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=4, lora_alpha=8, lora_dropout=0.0,
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"]))
    with torch.no_grad():                                   # pretend training happened (B starts at zero)
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.3)
    model.eval()
    return model, zero_shot, model.encode(TEXTS, normalize_embeddings=True)


def test_merged_copy_reloads_with_the_trained_behaviour_and_no_adapter(base_dir, tmp_path):
    model, zero_shot, trained = _tuned_model(base_dir)
    assert np.abs(trained - zero_shot).max() > 1e-3
    fresh = SentenceTransformer(str(base_dir), device="cpu")
    assert merge_lora_into_fresh(model, fresh) is True
    fresh.save_pretrained(str(tmp_path / "merged"))

    back = load_trained_model(tmp_path / "merged", 64)
    reloaded = back.encode(TEXTS, normalize_embeddings=True)
    assert not any("lora" in name for name, _ in back.named_parameters())
    assert np.allclose(reloaded, trained, atol=1e-4)
    assert not np.allclose(reloaded, zero_shot, atol=1e-4)
    assert any("lora" in name for name, _ in model.named_parameters())      # the trained model is untouched


def test_model_without_lora_is_reported_and_left_alone(base_dir):
    plain = SentenceTransformer(str(base_dir), device="cpu")
    other = SentenceTransformer(str(base_dir), device="cpu")
    assert merged_state_dict(plain) is None
    assert merge_lora_into_fresh(plain, other) is False
