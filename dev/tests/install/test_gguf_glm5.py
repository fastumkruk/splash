"""GLM-5.3-Flash's GGUFs (general.architecture glm5-next): the configuration
and tokenizer the installer derives from a header like
unsloth/GLM-5.3-Flash-GGUF's GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf
(file SHA-256 b59c030090f012b38213bc8c4f78ce10767f2693d730d0dbcd3dc16a5f69e2bc).
Its scalar metadata, read by HTTP range requests, is a fixture
(dev/tests/fixtures/model-configs/glm-5.3-flash), and so are the config.json
and the chat template of the release it was made from, zai-org/GLM-5.3-Flash."""

import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import pre_tokenizers
from transformers import AutoTokenizer

from dev.tests.installer_fixtures import (
    CONFIGS,
    CONTROL,
    NORMAL,
    UNUSED,
    USER_DEFINED,
    write_target,
)
from dev.tests.server_fixtures import NATIVE_CONTEXT
from install import gguf, models
from server import constraints
from server.chat_format import GLM
from server.chat_templates import NATIVE, TOP_LEVEL, ChatTemplates
from server.tokenization import PromptTokenizer

FIXTURES = CONFIGS / "glm-5.3-flash"
TEMPLATE = (CONFIGS.parent / "chat_templates/glm5.jinja").read_text()
BLOCKS = 46
LAYERS = 45
# GLM-5.3-Flash's added tokens from ID 154820: its control tokens, special,
# and the tags its template writes in text, user-defined and not special.
ADDED = [
    "<|endoftext|>",
    "[MASK]",
    "[gMASK]",
    "[sMASK]",
    "<sop>",
    "<eop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<|begin_of_image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
    "<|begin_of_transcription|>",
    "<|end_of_transcription|>",
    "<|code_prefix|>",
    "<|code_middle|>",
    "<|code_suffix|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "/nothink",
    "<|begin_of_box|>",
    "<|end_of_box|>",
    "<|image|>",
    "<|video|>",
]
BASE = 154820
# The pads filling the vocabulary to its size; the DFlash2 draft's mask token
# is [PAD154856].
PADS = [f"[PAD{index}]" for index in range(154856, 154880)]


def header_values():
    """The header's metadata: the fixture's architecture metadata and a
    tokenizer of GLM's 154880 tokens, its added tokens at their IDs."""
    tokens = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["12", "123"]
    tokens += [f"[base{index}]" for index in range(BASE - len(tokens))]
    return json.loads((FIXTURES / "gguf-metadata.json").read_text()) | {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "glm4",
        "tokenizer.ggml.tokens": tokens + ADDED + PADS,
        "tokenizer.ggml.token_type": [NORMAL] * BASE
        + [CONTROL] * 21
        + [USER_DEFINED] * 11
        + [CONTROL] * 4
        + [UNUSED] * len(PADS),
        "tokenizer.ggml.merges": ["1 2", "12 3"],
        "tokenizer.ggml.bos_token_id": 154822,
        "tokenizer.ggml.eos_token_id": 154820,
        "tokenizer.ggml.padding_token_id": 154820,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.eot_token_id": 154827,
        "tokenizer.ggml.eom_token_id": 154829,
        "tokenizer.chat_template": TEMPLATE,
    }


class Glm5GgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def metadata(self, values=None):
        path = write_target(
            self.root / "glm.gguf", header_values() if values is None else values, ()
        )
        return gguf.Metadata(path)

    def test_the_derived_config_is_glm5_s_own(self):
        # The keys and values of the release's text_config that the header
        # states: every size, the MoE router's, the layer patterns, the MLA's,
        # the indexer's, the KDA's, the hyper-connection's and the tokens that
        # end a turn, in the release's names.
        config = gguf.model_config(self.metadata())
        release = json.loads((FIXTURES / "config.json").read_text())
        self.assertEqual(config["model_type"], release["model_type"])
        text = config["text_config"]
        self.assertEqual(text, {key: release["text_config"][key] for key in text})
        self.assertEqual(
            set(text),
            {
                "model_type",
                "hidden_size",
                "num_hidden_layers",
                "vocab_size",
                "max_position_embeddings",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "intermediate_size",
                "moe_intermediate_size",
                "n_routed_experts",
                "n_shared_experts",
                "num_experts_per_tok",
                "norm_topk_prob",
                "scoring_func",
                "topk_method",
                "hidden_act",
                "routed_scaling_factor",
                "n_group",
                "topk_group",
                "first_k_dense_replace",
                "mlp_layer_types",
                "layer_types",
                "linear_attn_config",
                "kv_lora_rank",
                "q_lora_rank",
                "qk_head_dim",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
                "mla_use_nope",
                "index_n_heads",
                "index_head_dim",
                "index_kpool",
                "index_topk",
                "index_share_for_mtp_iteration",
                "index_kpool_always_select_tail",
                "index_kpool_compress",
                "indexer_rope_interleave",
                "indexer_types",
                "hc_mult",
                "hc_eps",
                "hc_sinkhorn_iters",
                "mhc",
                "num_nextn_predict_layers",
                "rms_norm_eps",
                "swiglu_limit",
                "eos_token_id",
            },
        )

    def test_each_derived_value_is_the_header_s(self):
        values = header_values()
        # Every fourth layer a DSA one, from the third.
        kv = [int(layer % 4 == 3) for layer in range(BLOCKS)]
        values |= {
            "glm5-next.attention.head_count_kv": kv,
            "glm5-next.expert_gating_func": 1,
            "glm5-next.expert_weights_norm": False,
            "glm5-next.leading_dense_block_count": 2,
        }
        text = gguf.model_config(self.metadata(values))["text_config"]
        self.assertEqual(
            text["layer_types"],
            [
                "deepseek_sparse_attention" if heads else "linear_attention"
                for heads in kv[:LAYERS]
            ],
        )
        self.assertEqual(
            text["linear_attn_config"]["kda_layers"],
            [layer for layer, heads in enumerate(kv[:LAYERS]) if not heads],
        )
        self.assertEqual(
            text["linear_attn_config"]["full_attn_layers"],
            [layer for layer, heads in enumerate(kv[:LAYERS]) if heads],
        )
        self.assertEqual(
            {
                key: text[key]
                for key in (
                    "scoring_func",
                    "norm_topk_prob",
                    "first_k_dense_replace",
                    "mlp_layer_types",
                    "num_hidden_layers",
                    "num_nextn_predict_layers",
                    "eos_token_id",
                )
            },
            {
                "scoring_func": "softmax",
                "norm_topk_prob": False,
                "first_k_dense_replace": 2,
                "mlp_layer_types": ["dense"] * 2 + ["sparse"] * (LAYERS - 2),
                # The MTP block, the 46th, is never loaded.
                "num_hidden_layers": LAYERS,
                "num_nextn_predict_layers": 1,
                # EOS, EOT and EOM: <|endoftext|>, <|user|> and <|observation|>.
                "eos_token_id": [154820, 154827, 154829],
            },
        )

    def test_metadata_the_config_cannot_state_is_refused(self):
        kv = header_values()["glm5-next.attention.head_count_kv"]
        for key, value, reason in (
            (
                "glm5-next.attention.head_count_kv",
                kv[:LAYERS],
                "glm5-next.attention.head_count_kv",
            ),
            (
                "glm5-next.attention.head_count_kv",
                [1.0] * BLOCKS,
                "glm5-next.attention.head_count_kv",
            ),
            (
                "glm5-next.attention.head_count_kv",
                1,
                "glm5-next.attention.head_count_kv",
            ),
            ("glm5-next.expert_gating_func", 3, "expert gating function: 3"),
            ("glm5-next.expert_weights_norm", 1, "glm5-next.expert_weights_norm"),
            (
                "glm5-next.leading_dense_block_count",
                LAYERS,
                "leading_dense_block_count",
            ),
            ("glm5-next.swiglu_clamp_exp", None, "glm5-next.swiglu_clamp_exp"),
            (
                "glm5-next.swiglu_clamp_exp",
                [10.0] * (BLOCKS - 1) + [9.0],
                "glm5-next.swiglu_clamp_exp",
            ),
            (
                "glm5-next.attention.indexer.index_share_mtp",
                None,
                "index_share_mtp",
            ),
            ("tokenizer.ggml.eot_token_id", None, "tokenizer.ggml.eot_token_id"),
            ("tokenizer.ggml.eot_token_id", 154820, "tokenizer.ggml.eot_token_id"),
            ("tokenizer.ggml.eom_token_id", 200000, "tokenizer.ggml.eom_token_id"),
        ):
            with self.subTest(key=key, value=value):
                values = header_values()
                if value is None:
                    del values[key]
                else:
                    values[key] = value
                with self.assertRaisesRegex(models.ModelError, reason):
                    gguf.model_config(self.metadata(values))

    def test_the_derived_tokenizer_is_glm_s_and_its_format_s(self):
        metadata = self.metadata()
        files = gguf.tokenizer_files(metadata)
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        tokenizer = AutoTokenizer.from_pretrained(
            self.root / "tokenizer", local_files_only=True
        )
        backend = json.loads(files["tokenizer/tokenizer.json"])
        # GLM's pattern, then byte-level BPE, and no normalizer: Qwen's NFC
        # would rewrite text GLM's tokenizer keeps.
        self.assertIsNone(backend["normalizer"])
        parts = backend["pre_tokenizer"]["pretokenizers"]
        self.assertEqual([part["type"] for part in parts], ["Split", "ByteLevel"])
        self.assertEqual(
            parts[0]["pattern"],
            {
                "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
                "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+"
                "|\\s+(?!\\S)|\\s+"
            },
        )
        # Digits in runs of three, letters one run, the space before them
        # part of the piece.
        pieces = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
        for text, spans in (
            ("12345", [(0, 3), (3, 5)]),
            ("日本語テキストabc", [(0, 10)]),
            ("hello world", [(0, 5), (5, 11)]),
        ):
            self.assertEqual([span for _, span in pieces(text)], spans)
        # No NFC: a combining accent stays apart.
        self.assertNotEqual(tokenizer.encode("e\u0301"), tokenizer.encode("é"))
        self.assertEqual(tokenizer.encode("123", add_special_tokens=False), [257])
        # The role tokens are special; the tags its template writes are text.
        assistant, think, end = 154828, 154841, 154820
        self.assertEqual(
            tokenizer.encode("<|assistant|><think>", add_special_tokens=False),
            [assistant, think],
        )
        self.assertEqual(
            tokenizer.decode([assistant, think, end], skip_special_tokens=True),
            "<think>",
        )
        self.assertEqual(
            (tokenizer.bos_token, tokenizer.eos_token, tokenizer.pad_token),
            ("[gMASK]", "<|endoftext|>", "<|endoftext|>"),
        )
        # The server reads it in GLM's chat format, reuses its prompts' tokens
        # after <|assistant|> and serves its template unchanged.
        constraints.validate_tokenizer(tokenizer, GLM)
        self.assertTrue(
            PromptTokenizer(tokenizer, GLM.message_boundary, NATIVE_CONTEXT).enabled
        )
        self.assertEqual(files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)
        template = ChatTemplates(tokenizer).select(None)
        self.assertEqual(template.later_system, NATIVE)
        self.assertEqual(template.later_tools, TOP_LEVEL)
        self.assertEqual(
            set(template.generation_prompts.values()),
            {("<|assistant|><think>", (154828, 154841))},
        )


if __name__ == "__main__":
    unittest.main()
