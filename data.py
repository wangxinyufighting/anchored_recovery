import json
import math
import random
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler, Subset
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


def load_raw_records(
    data_path: str,
    max_samples: int | None = None,
    shuffle_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Loads either a JSON array (.json) or line-delimited JSON (.jsonl).

    When `shuffle_seed` is provided together with `max_samples`, performs a
    deterministic seeded permutation over the full file before slicing to avoid
    unshuffled file-prefix bias.
    """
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
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
                if shuffle_seed is None and max_samples is not None and len(records) >= max_samples:
                    break

    if max_samples is not None and len(records) > max_samples:
        if shuffle_seed is not None:
            rng = random.Random(int(shuffle_seed))
            indices = list(range(len(records)))
            rng.shuffle(indices)
            records = [records[i] for i in indices[:max_samples]]
        else:
            records = records[:max_samples]
    return records


def apply_chat_template_safe(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Applies chat template with enable_thinking=False for Qwen3-style thinking templates."""
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if "enable_thinking" in tmpl:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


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
    formatted_prompt = apply_chat_template_safe(
        tokenizer, prompt_msgs, add_generation_prompt=True
    )
    formatted_full = apply_chat_template_safe(
        tokenizer, messages, add_generation_prompt=False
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
        shuffle_seed: int | None = None,
    ):
        raw = load_raw_records(data_path, max_samples=max_samples, shuffle_seed=shuffle_seed)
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


class ListTokenDataset(Dataset):
    """Lightweight Dataset wrapper around pre-tokenized {'input_ids': ..., 'labels': ...} dicts."""

    def __init__(self, samples: list[dict[str, Any]]):
        self.samples = [{"input_ids": s["input_ids"], "labels": s["labels"]} for s in samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def build_stratified_domain_probe(
    dataset: PreTokenizedChatDataset,
    num_samples: int = 500,
    seed: int = 42,
) -> Subset:
    """
    Constructs a length-stratified domain probe Subset directly from `dataset`
    (4 equal-sized length quartiles, uniform sampling without replacement within each).
    """
    n_total = len(dataset)
    if n_total <= num_samples:
        return Subset(dataset, list(range(n_total)))

    sorted_indices = sorted(range(n_total), key=lambda i: dataset.lengths[i])
    g = torch.Generator()
    g.manual_seed(int(seed))

    base_quota = num_samples // 4
    remainder = num_samples % 4
    selected_indices: list[int] = []

    for q in range(4):
        q_start = (q * n_total) // 4
        q_end = ((q + 1) * n_total) // 4
        q_pool = sorted_indices[q_start:q_end]
        quota = base_quota + (1 if q < remainder else 0)
        take = min(quota, len(q_pool))
        if take > 0:
            perm = torch.randperm(len(q_pool), generator=g)[:take].tolist()
            selected_indices.extend(q_pool[idx] for idx in perm)

    # Top up any deficit (e.g., when n_total is small and a quartile has fewer items than its quota)
    if len(selected_indices) < num_samples:
        selected_set = set(selected_indices)
        remaining = [idx for idx in sorted_indices if idx not in selected_set]
        deficit = min(num_samples - len(selected_indices), len(remaining))
        if deficit > 0:
            perm = torch.randperm(len(remaining), generator=g)[:deficit].tolist()
            selected_indices.extend(remaining[idx] for idx in perm)

    return Subset(dataset, selected_indices)


@torch.no_grad()
def synthesize_base_self_anchor_probe(
    base_model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    target_raw_samples: int = 144,  # 144 * (1 - 0.10) ~= 130 >= 128 OOD samples kept
    gen_batch_size: int = 32,
    top_k_starters: int = 512,
    starter_temp_power: float = 0.5,
    max_user_new_tokens: int = 96,
    max_asst_new_tokens: int = 256,
    min_asst_valid_tokens: int = 16,
    max_length: int = 4096,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
) -> list[dict[str, Any]]:
    """
    Zero-external-data base-model self-anchor synthesis (Magpie-style empty-prefix prior extraction):
    1. Extracts empty-prefix tokens `pre_user_ids` before the user's first content token.
    2. Performs tempered first-token stratified sampling without replacement across top-K valid tokens.
    3. Executes rank-sharded two-turn on-policy rollouts (user query -> assistant response) in batches.
    4. Tokenizes via `tokenize_messages`, gathers across ranks in deterministic starter order, and caps at `target_raw_samples`.
    """
    base_model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    has_chat_template = bool(getattr(tokenizer, "chat_template", None))

    # 1. Template-agnostic empty-prefix & stop-token extraction
    user_stop_ids: list[int] = []
    if has_chat_template:
        sentinel = "__TMSC_SELF_ANCHOR_QUERY__"
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": sentinel}],
            tokenize=False,
            add_generation_prompt=True,
        )
        pre_user_str, post_user_str = rendered.split(sentinel, maxsplit=1)
        pre_user_ids = tokenizer(pre_user_str, add_special_tokens=False)["input_ids"]
        post_ids = tokenizer(post_user_str, add_special_tokens=False)["input_ids"]
        if not post_ids:
            post_ids = tokenizer(post_user_str.lstrip(), add_special_tokens=False)["input_ids"]
        user_stop_ids = sorted(
            {tid for tid in [tokenizer.eos_token_id, post_ids[0] if post_ids else None] if tid is not None}
        )
        if not pre_user_ids:
            if tokenizer.bos_token_id is not None:
                pre_user_ids = [tokenizer.bos_token_id]
            elif tokenizer.eos_token_id is not None:
                pre_user_ids = [tokenizer.eos_token_id]
    else:
        if tokenizer.bos_token_id is not None:
            pre_user_ids = [tokenizer.bos_token_id]
        else:
            pre_user_ids = tokenizer("\n", add_special_tokens=False)["input_ids"]
            if not pre_user_ids and tokenizer.eos_token_id is not None:
                pre_user_ids = [tokenizer.eos_token_id]

    # 2. First-token stratified starter selection (identical seed across ranks)
    prefix_tensor = torch.tensor([pre_user_ids], device=device, dtype=torch.long)
    logits = base_model(input_ids=prefix_tensor, use_cache=False).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)

    k_top = min(int(top_k_starters), int(probs.numel()))
    top_probs, top_ids = torch.topk(probs, k=k_top)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    closing_punct = {")", "]", "}", ",", ".", ";", ":", "!", "?"}

    valid_ids: list[int] = []
    valid_probs: list[float] = []
    for tid, p_val in zip(top_ids.tolist(), top_probs.tolist()):
        if tid in special_ids:
            continue
        decoded = tokenizer.decode([tid])
        stripped = decoded.strip()
        if not stripped or "\ufffd" in decoded or stripped in closing_punct:
            continue
        valid_ids.append(tid)
        valid_probs.append(max(float(p_val), 1e-12))

    if not valid_ids:
        valid_ids = top_ids.tolist()
        valid_probs = [max(float(p), 1e-12) for p in top_probs.tolist()]

    weights = torch.tensor(valid_probs, dtype=torch.float64).pow(float(starter_temp_power))
    n_cand = max(int(math.ceil(int(target_raw_samples) * 1.25)), 1)
    g = torch.Generator()
    g.manual_seed(int(seed))
    sampled_pos = torch.multinomial(
        weights,
        num_samples=n_cand,
        replacement=len(valid_ids) < n_cand,
        generator=g,
    ).tolist()
    cand_starters = [valid_ids[i] for i in sampled_pos]

    # 3. Rank-sharded batched rollout
    eff_world = max(int(world_size), 1)
    eff_rank = int(rank) % eff_world
    my_orig_indices = list(range(eff_rank, len(cand_starters), eff_world))
    local_records: list[tuple[int, dict[str, Any]]] = []
    user_stop_set = set(user_stop_ids)

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        bs = max(int(gen_batch_size), 1)
        for start in range(0, len(my_orig_indices), bs):
            batch_orig = my_orig_indices[start : start + bs]
            prompt_seqs = [pre_user_ids + [cand_starters[idx]] for idx in batch_orig]
            prompt_in = torch.tensor(prompt_seqs, device=device, dtype=torch.long)
            prompt_mask = torch.ones_like(prompt_in)

            if has_chat_template:
                # Turn 1: complete user query
                eos_turn1: Any = user_stop_ids if user_stop_ids else tokenizer.eos_token_id
                user_out = base_model.generate(
                    input_ids=prompt_in,
                    attention_mask=prompt_mask,
                    max_new_tokens=max_user_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    eos_token_id=eos_turn1,
                    pad_token_id=pad_id,
                    use_cache=True,
                )

                valid_queries: list[tuple[int, str]] = []
                prefix_len = len(pre_user_ids)
                for orig_idx, seq_out in zip(batch_orig, user_out):
                    q_ids = seq_out[prefix_len:].tolist()
                    cut = len(q_ids)
                    for pos, tid in enumerate(q_ids):
                        if tid in user_stop_set or tid == pad_id:
                            cut = pos
                            break
                    q_ids = q_ids[:cut]
                    if len(q_ids) < 4:
                        continue
                    user_text = tokenizer.decode(q_ids, skip_special_tokens=True).strip()
                    if not user_text:
                        continue
                    valid_queries.append((orig_idx, user_text))

                if not valid_queries:
                    continue

                # Turn 2: generate native assistant response
                asst_prompts = [
                    apply_chat_template_safe(
                        tokenizer,
                        [{"role": "user", "content": u_text}],
                        add_generation_prompt=True,
                    )
                    for _, u_text in valid_queries
                ]
                asst_enc = tokenizer(
                    asst_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                asst_in = asst_enc["input_ids"].to(device)
                asst_mask = asst_enc["attention_mask"].to(device)
                padded_prompt_len = asst_in.size(1)

                asst_out = base_model.generate(
                    input_ids=asst_in,
                    attention_mask=asst_mask,
                    max_new_tokens=max_asst_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=pad_id,
                    use_cache=True,
                )

                for (orig_idx, user_text), seq_out in zip(valid_queries, asst_out):
                    a_ids = seq_out[padded_prompt_len:].tolist()
                    asst_text = tokenizer.decode(a_ids, skip_special_tokens=True).strip()
                    if not asst_text:
                        continue
                    messages = [
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": asst_text},
                    ]
                    tok = tokenize_messages(messages, tokenizer=tokenizer, max_length=max_length)
                    n_valid_asst = sum(lbl != -100 for lbl in tok["labels"][1:])
                    if n_valid_asst < min_asst_valid_tokens:
                        continue
                    local_records.append(
                        (
                            orig_idx,
                            {
                                "input_ids": tok["input_ids"],
                                "labels": tok["labels"],
                                "messages": messages,
                                "starter_token_id": cand_starters[orig_idx],
                            },
                        )
                    )
            else:
                # Raw base model fallback: single-turn continuation, mask first 32 tokens
                cont_out = base_model.generate(
                    input_ids=prompt_in,
                    attention_mask=prompt_mask,
                    max_new_tokens=max_user_new_tokens + max_asst_new_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                for orig_idx, seq_out in zip(batch_orig, cont_out):
                    seq_ids = seq_out.tolist()[:max_length]
                    if len(seq_ids) <= 33:
                        continue
                    labels = [-100] * 32 + seq_ids[32:]
                    n_valid = sum(lbl != -100 for lbl in labels[1:])
                    if n_valid < min_asst_valid_tokens:
                        continue
                    text = tokenizer.decode(seq_ids, skip_special_tokens=True)
                    local_records.append(
                        (
                            orig_idx,
                            {
                                "input_ids": seq_ids,
                                "labels": labels,
                                "messages": [{"role": "assistant", "content": text}],
                                "starter_token_id": cand_starters[orig_idx],
                            },
                        )
                    )
    finally:
        tokenizer.padding_side = orig_padding_side

    # 4. Gather across ranks in deterministic starter order and cap at target_raw_samples
    if eff_world > 1 and dist.is_available() and dist.is_initialized():
        gathered: list[Any] = [None for _ in range(eff_world)]
        dist.all_gather_object(gathered, local_records)
        all_records = [item for rank_list in gathered if rank_list for item in rank_list]
    else:
        all_records = local_records

    all_records.sort(key=lambda pair: pair[0])
    return [rec for _, rec in all_records[:target_raw_samples]]

