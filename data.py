import json
import math
from typing import Any

import torch
from torch.utils.data import Dataset, Sampler
from transformers import PreTrainedTokenizerBase


def _extract_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """Supports both ChatML JSONL (`messages`) and Alpaca JSON (`instruction`/`input`/`output`)."""
    if "messages" in item and isinstance(item["messages"], list):
        return item["messages"]
    if "instruction" in item and "output" in item:
        user_content = str(item["instruction"]) + str(item.get("input") or "")
        return [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": str(item["output"])},
        ]
    raise ValueError(f"Unsupported sample format with keys: {list(item.keys())}")


def load_raw_records(data_path: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Loads either a JSON array (.json) or line-delimited JSON (.jsonl)."""
    records: list[dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        first_char = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                first_char = ch
                break
        f.seek(0)

        if first_char == "[":
            records = json.load(f)
            if max_samples is not None:
                records = records[:max_samples]
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
                if max_samples is not None and len(records) >= max_samples:
                    break
    return records


def tokenize_messages(
    messages: list[dict[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 4096,
    ignore_index: int = -100,
) -> dict[str, list[int]]:
    """Tokenizes a multi-turn conversation and masks all non-assistant prompt tokens with `ignore_index`."""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("Each record must end with an assistant message.")

    prompt_msgs = messages[:-1]
    formatted_prompt = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    formatted_full = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    tok_full = tokenizer(
        formatted_full,
        truncation=False,
        padding=False,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    full_ids: list[int] = tok_full["input_ids"]
    offsets = tok_full.get("offset_mapping")

    if offsets is not None:
        prompt_char_len = len(formatted_prompt)
        completion_start = next(
            (idx for idx, (start, _) in enumerate(offsets) if start >= prompt_char_len),
            len(full_ids),
        )
    else:
        prompt_ids_only = tokenizer(
            formatted_prompt,
            truncation=False,
            padding=False,
            add_special_tokens=False,
        )["input_ids"]
        completion_start = len(prompt_ids_only)

    prompt_ids = full_ids[:completion_start]
    completion_ids = full_ids[completion_start:]

    if max_length is not None and len(full_ids) > max_length:
        if len(completion_ids) >= max_length:
            completion_ids = completion_ids[-max_length:]
            prompt_ids = []
        else:
            max_prompt = max_length - len(completion_ids)
            prompt_ids = prompt_ids[-max_prompt:] if max_prompt > 0 else []
        input_ids = prompt_ids + completion_ids
    else:
        input_ids = full_ids

    # Ensure at least 1 prompt token so shifted labels[:, 1:] aligns with hidden_states[:, :-1]
    if len(prompt_ids) == 0 and len(input_ids) > 1:
        prompt_ids = input_ids[:1]

    labels = [ignore_index] * len(input_ids)
    start_idx = len(prompt_ids)
    labels[start_idx:] = input_ids[start_idx:]

    return {"input_ids": input_ids, "labels": labels}


class PreTokenizedChatDataset(Dataset):
    """Pre-tokenizes once at startup so epochs/stages incur zero tokenization overhead."""

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 4096,
        max_samples: int | None = None,
    ):
        raw = load_raw_records(data_path, max_samples=max_samples)
        self.samples: list[dict[str, list[int]]] = []
        self.lengths: list[int] = []
        for item in raw:
            msgs = _extract_messages(item)
            tok = tokenize_messages(msgs, tokenizer=tokenizer, max_length=max_length)
            # Keep only samples with at least 1 valid response token after shifting
            if any(lbl != -100 for lbl in tok["labels"][1:]):
                self.samples.append(tok)
                self.lengths.append(len(tok["input_ids"]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class LengthGroupedDistributedSampler(Sampler[int]):
    """
    Distributed sampler that groups similarly sized sequences into mega-batches
    before shuffling batches, cutting wasted padding FLOPs by 1.5x-2x losslessly.
    """

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        mega_batch_mult: int = 50,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.mega_batch_size = max(batch_size * num_replicas * mega_batch_mult, batch_size * num_replicas)
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.lengths) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.lengths), generator=g).tolist()

        # Pad to be evenly divisible by num_replicas
        if len(indices) < self.total_size:
            indices += indices[: self.total_size - len(indices)]

        # Sort within each mega-batch by length, then shuffle the resulting micro-batches
        grouped: list[int] = []
        for start in range(0, len(indices), self.mega_batch_size):
            chunk = indices[start : start + self.mega_batch_size]
            chunk.sort(key=lambda idx: self.lengths[idx], reverse=True)
            grouped.extend(chunk)

        group_step = self.batch_size * self.num_replicas
        batches = [grouped[i : i + group_step] for i in range(0, len(grouped), group_step)]
        batch_order = torch.randperm(len(batches), generator=g).tolist()
        ordered = [idx for b_idx in batch_order for idx in batches[b_idx]]

        # Subsample for this rank (strided within each global batch so lengths stay matched)
        rank_indices: list[int] = []
        for i in range(0, len(ordered), group_step):
            global_batch = ordered[i : i + group_step]
            rank_indices.extend(global_batch[self.rank :: self.num_replicas])

        return iter(rank_indices[: self.num_samples])

    def __len__(self) -> int:
        return self.num_samples


class DynamicPaddingCollator:
    """Right-pads each batch to the longest sequence in the batch (compatible with SDPA/FA2)."""

    def __init__(self, pad_token_id: int, ignore_index: int = -100, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        bs = len(batch)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), self.ignore_index, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
