# -*- coding: utf-8 -*-
"""BC（Behavior-Contrastive）loss —— 让 student 对兴趣 z 的预测依赖其行为证据。

对每个 (u, z, H, H^-, H^ctl)：
  CE(H, z)    = 模型在完整历史下生成目标兴趣 z 的 CE
  CE(H^-, z)  = 模型在「删 target 证据的历史」下生成目标扩展兴趣 z 的 CE
  CE(H^ctl, z) = 在「删 control」下同样生成 z 的 CE
  delta_tgt = CE(H^-, z) - CE(H, z)
  delta_ctl = CE(H^ctl, z) - CE(H, z)
  L_sens = [ m - (CE(H^-, z) - stopgrad(CE(H, z))) ]_+
  L_anchor = SmoothL1(CE(H^ctl, z), stopgrad(CE(H, z)))
  L_BC = L_sens + alpha * L_anchor

直觉：删掉 z 的真实证据后，z 的 loss 应显著上升；删除匹配的无关记录时，
预测应保持近似不变。相关证据敏感性与 matched-control 不变性分别受到
方向明确的约束，避免相对 hinge 仅通过压低 control CE 来改善差值。
full-history 分支只提供停止梯度的稳定锚点。
由 train_qwen3.py 在 SFT 主循环里调用（joint 训练，同 config，loss = L_SFT + λ_bc·L_BC）。
"""
import json
import os
import random
import re
import torch
from torch.nn import functional as F


_SHAPE_LOGGED = False


def _assistant_mask(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """复刻 qwen3_dataset 的 assistant loss mask：只 mask 掉 assistant 段。"""
    as_start = tokenizer.encode("<|im_start|>assistant\n")
    im_end = tokenizer.encode("<|im_end|>\n") or tokenizer.encode("<|im_end|>")
    ids = input_ids.tolist()
    mask = [0] * len(ids)
    i = 0
    while i <= len(ids) - len(as_start):
        if ids[i:i + len(as_start)] != as_start:
            i += 1
            continue
        cs = i + len(as_start)
        j = cs
        found = False
        while j <= len(ids) - len(im_end):
            if ids[j:j + len(im_end)] == im_end:
                found = True
                break
            j += 1
        if not found:
            for k in range(cs, len(ids)):
                mask[k] = 1
            break
        for k in range(cs, j):
            mask[k] = 1
        i = j + len(im_end)
    mask[-1] = 0  # 最后 EOS 不参与
    return torch.tensor(mask, dtype=torch.long)


def _target_char_span(assistant_target: str, z: str, z_field: str):
    """Locate z as one complete list item inside its intended output field."""
    prefix = f"{z_field}："
    matches = []
    cursor = 0
    for line in assistant_target.splitlines(keepends=True):
        plain = line.rstrip("\r\n")
        if plain.startswith(prefix):
            value_start = cursor + len(prefix)
            values = plain[len(prefix):]
            for item in re.finditer(r"[^、,，]+", values):
                raw = item.group(0)
                stripped = raw.strip()
                if stripped == z:
                    left_trim = len(raw) - len(raw.lstrip())
                    start = value_start + item.start() + left_trim
                    matches.append((start, start + len(stripped)))
        cursor += len(line)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one target item z={z!r} in field={z_field!r}; "
            f"found {len(matches)}"
        )
    return matches[0]


def tokenize_bc_entry(tokenizer, system: str, user_text: str, z: str,
                      z_field: str = "兴趣扩展标签", assistant_target: str = None):
    """Tokenize one BC branch and mask only z in its deployed output field.

    New evidence-target packs carry the complete four-field SFT response in
    ``assistant_target``.  Keeping that response as context makes the loss
    measure the probability of z at its actual generation position.  The
    fallback preserves compatibility with legacy raw data and old packs.
    """
    if assistant_target is None:
        assistant_target = f"{z_field}：{z}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_target},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text += tokenizer.pad_token or ""
    encoded = tokenizer(
        text,
        return_tensors="pt",
        padding=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    input_ids = encoded["input_ids"][0]
    offsets = encoded["offset_mapping"][0]
    target_start, target_end = _target_char_span(assistant_target, z, z_field)
    marker = "<|im_start|>assistant\n"
    marker_start = text.rfind(marker)
    if marker_start < 0:
        raise ValueError("Assistant marker is absent from rendered chat template")
    # Qwen3's template may inject a <think> block between the assistant marker
    # and the supplied answer, so the answer does not necessarily start right
    # after the marker.
    content_start = text.rfind(assistant_target)
    if content_start < marker_start + len(marker):
        raise ValueError("Assistant target is absent after the assistant marker")
    target_start += content_start
    target_end += content_start
    mask = torch.zeros_like(input_ids, dtype=torch.long)
    for idx, (start, end) in enumerate(offsets.tolist()):
        if start < target_end and end > target_start:
            mask[idx] = 1
    if int(mask.sum()) == 0:
        raise ValueError(f"No target tokens found for z={z!r} in field={z_field!r}")
    return input_ids, mask


def _collate(seqs):
    """把 (input_ids, mask) 元组列表 pad 成 batch。"""
    L = max(s[0].shape[0] for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    msk = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, (id_t, mask_t) in enumerate(seqs):
        ids[i, :id_t.shape[0]] = id_t
        msk[i, :mask_t.shape[0]] = mask_t
    return ids, msk


class BCBatchLoader:
    """读包含 full/minus/control 三分支的 BC JSONL，tokenize 成 batch。

    每次 next() 返回 (input_ids_minus, mask_minus, input_ids_ctl, mask_ctl)，各 [B, L]。
    """

    def __init__(self, jsonl_path, tokenizer, system, batch_size, device,
                 shuffle=True, rank=0, world_size=1, seed=0, include_full=False):
        indexed_entries = []
        with open(jsonl_path, encoding="utf-8") as f:
            for source_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                indexed_entries.append(
                    (source_idx, (
                        d.get("user_full"), d["user_minus"], d["user_ctl"], d["z"],
                        d.get("z_field", "兴趣扩展标签"), d.get("assistant_target"),
                    ))
                )
        self.tokenizer = tokenizer
        self.system = system
        self.batch_size = batch_size
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.shuffle = shuffle
        self.include_full = include_full
        self.global_size = len(indexed_entries)
        self._all_entries = indexed_entries
        self.epoch = 0
        self.idx = 0
        self._reset_epoch()

    def _reset_epoch(self):
        """Deterministically shuffle globally, then assign disjoint rows to each rank."""
        indexed_entries = list(self._all_entries)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indexed_entries)
        local_entries = indexed_entries[self.rank::self.world_size]
        self.source_indices = [source_idx for source_idx, _ in local_entries]
        self.entries = [entry for _, entry in local_entries]
        self.idx = 0

    def __len__(self):
        return (len(self.entries) + self.batch_size - 1) // self.batch_size

    def next_batch(self):
        if not self.entries:
            raise RuntimeError(
                f"BC rank {self.rank} received no data from {self.global_size} rows "
                f"across world_size={self.world_size}"
            )
        batch = []
        while len(batch) < self.batch_size:
            if self.idx >= len(self.entries):
                self.epoch += 1
                self._reset_epoch()
            take = min(self.batch_size - len(batch), len(self.entries) - self.idx)
            batch.extend(self.entries[self.idx:self.idx + take])
            self.idx += take
        out = []
        for uf, um, uc, z, z_field, assistant_target in batch:
            mi = tokenize_bc_entry(
                self.tokenizer, self.system, um, z, z_field, assistant_target
            )
            ci = tokenize_bc_entry(
                self.tokenizer, self.system, uc, z, z_field, assistant_target
            )
            if self.include_full:
                if uf is None:
                    raise ValueError("Stable BC requires user_full in every raw entry")
                fi = tokenize_bc_entry(
                    self.tokenizer, self.system, uf, z, z_field, assistant_target
                )
                out.append((fi[0].to(self.device), fi[1].to(self.device),
                            mi[0].to(self.device), mi[1].to(self.device),
                            ci[0].to(self.device), ci[1].to(self.device)))
            else:
                out.append((mi[0].to(self.device), mi[1].to(self.device),
                            ci[0].to(self.device), ci[1].to(self.device)))
        return out


class BCPackedLoader:
    """Read one prebuilt synchronized BC pack per rank and optimizer step."""

    def __init__(self, pack_dir, tokenizer, system, device, rank=0,
                 world_size=1, max_length=32768, include_full=False,
                 reference_dir=None):
        self.pack_dir = pack_dir
        self.tokenizer = tokenizer
        self.system = system
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.max_length = max_length
        self.include_full = include_full
        metadata_path = os.path.join(pack_dir, "metadata.json")
        with open(metadata_path, encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.objective_mode = (
            "directional"
            if self.metadata.get("format") == "bc_evidence_target_user_epoch_v4"
            else "relative"
        )
        if self.metadata.get("world_size") != world_size:
            raise ValueError(
                f"BC packs were built for world_size={self.metadata.get('world_size')}, "
                f"but training uses world_size={world_size}"
            )
        rank_path = os.path.join(pack_dir, f"rank-{rank:02d}.jsonl")
        with open(rank_path, encoding="utf-8") as f:
            self.packs = [json.loads(line) for line in f if line.strip()]
        self.reference_records = None
        if reference_dir is not None:
            reference_metadata_path = os.path.join(reference_dir, "metadata.json")
            with open(reference_metadata_path, encoding="utf-8") as f:
                reference_metadata = json.load(f)
            if reference_metadata.get("format") != "bc_frozen_full_ce_reference_v1":
                raise ValueError("Unsupported frozen BC reference format")
            if (
                os.path.realpath(reference_metadata.get("source_pack", ""))
                != os.path.realpath(pack_dir)
                or int(reference_metadata.get("world_size", -1)) != world_size
            ):
                raise ValueError("Frozen BC reference does not match this pack layout")
            reference_path = os.path.join(
                reference_dir, f"rank-{rank:02d}.reference.jsonl"
            )
            with open(reference_path, encoding="utf-8") as f:
                self.reference_records = [
                    json.loads(line) for line in f if line.strip()
                ]
            if len(self.reference_records) != len(self.packs):
                raise ValueError(
                    f"BC reference/pack count mismatch on rank {rank}: "
                    f"{len(self.reference_records)} vs {len(self.packs)}"
                )
            for idx, (record, pack) in enumerate(
                zip(self.reference_records, self.packs)
            ):
                expected_keys = [
                    [str(row["user_id"]), row["z"]] for row in pack["entries"]
                ]
                if (
                    record.get("pack_id") != pack.get("pack_id")
                    or record.get("keys") != expected_keys
                    or len(record.get("ce_full_ref", [])) != len(expected_keys)
                ):
                    raise ValueError(
                        f"BC frozen reference alignment failed at rank={rank}, line={idx}"
                    )
            self.objective_mode = "frozen_reference_directional"
        self.global_size = int(self.metadata["selected_pairs"])
        self.idx = 0

    def __len__(self):
        return len(self.packs)

    def _pack_branch(self, entries, user_key):
        seqs = [
            tokenize_bc_entry(
                self.tokenizer,
                self.system,
                row[user_key],
                row["z"],
                row.get("z_field", "兴趣扩展标签"),
                row.get("assistant_target"),
            )
            for row in entries
        ]
        lengths = [int(ids.numel()) for ids, _ in seqs]
        total = sum(lengths)
        if total > self.max_length:
            raise ValueError(
                f"BC {user_key} branch has {total} tokens, exceeds {self.max_length}"
            )

        input_ids = torch.cat([ids for ids, _ in seqs], dim=0)
        position_ids = torch.cat(
            [torch.arange(length, dtype=torch.long) for length in lengths], dim=0
        )
        cu_seqlens = [0]
        target_positions = []
        target_labels = []
        target_groups = []
        offset = 0
        for group, ((ids, mask), length) in enumerate(zip(seqs, lengths)):
            keep = (mask[1:] == 1).nonzero(as_tuple=False).squeeze(1)
            if keep.numel() == 0:
                raise ValueError(f"BC entry {group} has no assistant target tokens")
            target_positions.append(keep + offset)
            target_labels.append(ids[keep + 1])
            target_groups.append(torch.full_like(keep, group))
            offset += length
            cu_seqlens.append(offset)

        # Match the main packed dataset: fixed 32K budget, 8-token alignment,
        # plus a separate 64-token padding sequence for FlashAttention.
        padded_length = ((max(self.max_length, total) + 7) // 8) * 8 + 64
        padding_len = padded_length - total
        input_ids = F.pad(
            input_ids, (0, padding_len), value=self.tokenizer.pad_token_id
        ).unsqueeze(0)
        position_ids = F.pad(position_ids, (0, padding_len), value=0).unsqueeze(0)
        cu_seqlens.append(padded_length)
        return {
            "input_ids": input_ids.to(self.device),
            "position_ids": position_ids.to(self.device),
            "cu_seqlens": torch.tensor(
                cu_seqlens, dtype=torch.int32, device=self.device
            ),
            "target_positions": torch.cat(target_positions).to(self.device),
            "target_labels": torch.cat(target_labels).to(self.device),
            "target_groups": torch.cat(target_groups).to(self.device),
            "num_entries": len(entries),
            "unpadded_tokens": total,
        }

    def next_batch(self):
        if self.idx >= len(self.packs):
            raise StopIteration(
                f"BC rank {self.rank} exhausted after {len(self.packs)} packs"
            )
        pack = self.packs[self.idx]
        self.idx += 1
        entries = pack["entries"]
        result = {
            "minus": self._pack_branch(entries, "user_minus"),
            "control": self._pack_branch(entries, "user_ctl"),
            "num_entries": len(entries),
            "pack_id": pack["pack_id"],
            "local_pack_idx": pack["local_pack_idx"],
            "is_padding_repeat": bool(pack.get("is_padding_repeat", False)),
            "objective_mode": self.objective_mode,
        }
        if self.reference_records is not None:
            reference = self.reference_records[self.idx - 1]
            result["ce_full_ref"] = torch.tensor(
                reference["ce_full_ref"], dtype=torch.float32, device=self.device
            )
        if self.include_full:
            result["full"] = self._pack_branch(entries, "user_full")
        return result


def compute_bc_forward_backward(model, entries, margin, bc_lambda=1.0,
                                invariance_weight=1.0, control_epsilon=0.05,
                                full_anchor_weight=0.0, ignore_index=-100):
    """逐个 entry：两次前向 + margin，立即 backward（规避梯度检查点多次 forward 的 activation 串扰）。

    BC 梯度按 local batch mean 归一化，再与 SFT 梯度相加。
    返回 detach 后的平均 loss 和可聚合的诊断统计。
    """
    if not entries:
        raise ValueError("BC entries must be non-empty")
    batch_size = len(entries)

    def ce_single(ids, mask):
        global _SHAPE_LOGGED
        # 关键：训练用 --use_chunked_loss_computer 时，model 前向返回的是 last_hidden_state
        # [L, D]（2048 维），而非词表 logits [L, V]。必须手动经 lm_head 投影到 [N, V] 再算 CE，
        # 否则 labels（token id 最大 151668）会超出 n_classes（2048），触发 CUDA device-side assert。
        ids1 = ids.unsqueeze(0)                       # [1, L]
        out = model(input_ids=ids1, attention_mask=None, labels=None, use_cache=False)
        hidden = out.logits[0]                        # [L, D]（chunked 下为 last_hidden_state）
        # 预测位置 j：用 hidden[j] 预测 token j+1；只对 assistant 目标算 loss
        keep = (mask[1:] == 1).nonzero(as_tuple=False).squeeze(1)  # [N] 预测位置下标
        if keep.numel() == 0:
            return hidden[0, 0] * 0.0                 # 无有效目标：零损失（保留梯度路径）
        logits = model.lm_head(hidden[keep])          # [N, V] 完整词表 logits
        labels = ids[keep + 1]                        # [N] 待预测的 assistant token
        if not _SHAPE_LOGGED:
            _SHAPE_LOGGED = True
            import torch.distributed as dist
            try:
                r = dist.get_rank()
            except Exception:
                r = 0
            if r == 0:
                print(f"[BC] logits={tuple(logits.shape)} labels max={int(labels.max())} "
                      f"min={int(labels.min())}", flush=True)
        return F.cross_entropy(logits.float(), labels, reduction="mean")

    losses = []
    rank_losses = []
    invariance_losses = []
    ce_full_values = []
    ce_minus_values = []
    ce_ctl_values = []
    delta_target_values = []
    delta_control_values = []
    gaps = []
    margin_satisfied = []
    control_invariant = []
    for entry in entries:
        if len(entry) == 6:
            full_ids, full_mask, minus_ids, minus_mask, ctl_ids, ctl_mask = entry
            ce_full = ce_single(full_ids, full_mask)
        elif len(entry) == 4 and invariance_weight == 0:
            minus_ids, minus_mask, ctl_ids, ctl_mask = entry
            ce_full = None
        else:
            raise ValueError("Stable BC requires full/minus/control branches")
        ce_minus = ce_single(minus_ids, minus_mask)
        ce_ctl = ce_single(ctl_ids, ctl_mask)
        if ce_full is None:
            # Legacy two-branch BC. Use control as the reporting reference only.
            ce_full = ce_ctl
        delta_target = ce_minus - ce_full
        delta_control = ce_ctl - ce_full
        gap = delta_target - delta_control
        rank_loss = F.relu(margin - gap)
        # Anchor the matched-control response to the current full-history
        # response. Detaching the full branch makes it a reference instead of
        # symmetrically moving both sides of the constraint.
        invariance_loss = F.smooth_l1_loss(
            ce_ctl, ce_full.detach(), reduction="mean", beta=1.0
        )
        loss = rank_loss + invariance_weight * invariance_loss
        # Each entry is backpropagated immediately to avoid retaining multiple
        # checkpointed graphs, but the scale must equal a local-batch mean.
        (bc_lambda * loss / batch_size).backward()
        losses.append(loss.detach())
        rank_losses.append(rank_loss.detach())
        invariance_losses.append(invariance_loss.detach())
        ce_full_values.append(ce_full.detach())
        ce_minus_values.append(ce_minus.detach())
        ce_ctl_values.append(ce_ctl.detach())
        delta_target_values.append(delta_target.detach())
        delta_control_values.append(delta_control.detach())
        gaps.append(gap.detach())
        margin_satisfied.append((gap.detach() >= margin).to(torch.float32))
        control_invariant.append(
            (delta_control.detach().abs() <= control_epsilon).to(torch.float32)
        )

    stats = {
        "loss_sum": torch.stack(losses).sum(),
        "rank_loss_sum": torch.stack(rank_losses).sum(),
        "full_anchor_loss_sum": torch.zeros_like(torch.stack(losses).sum()),
        "invariance_loss_sum": torch.stack(invariance_losses).sum(),
        "reference_ce_sum": torch.stack(ce_full_values).sum(),
        "ce_full_sum": torch.stack(ce_full_values).sum(),
        "ce_minus_sum": torch.stack(ce_minus_values).sum(),
        "ce_ctl_sum": torch.stack(ce_ctl_values).sum(),
        "delta_target_sum": torch.stack(delta_target_values).sum(),
        "delta_control_sum": torch.stack(delta_control_values).sum(),
        "gap_sum": torch.stack(gaps).sum(),
        "margin_satisfied_sum": torch.stack(margin_satisfied).sum(),
        "control_invariant_sum": torch.stack(control_invariant).sum(),
        "count": torch.tensor(float(batch_size), device=losses[0].device),
    }
    return stats["loss_sum"] / stats["count"], stats


def compute_packed_bc_forward_backward(model, packed, margin, bc_lambda=1.0,
                                       invariance_weight=1.0,
                                       control_epsilon=0.05,
                                       full_anchor_weight=0.0):
    """Compute pair-level BC loss from two synchronized packed branches."""
    global _SHAPE_LOGGED

    def branch_ce(branch):
        global _SHAPE_LOGGED
        out = model(
            input_ids=branch["input_ids"],
            attention_mask=None,
            position_ids=branch["position_ids"],
            cu_seqlens=branch["cu_seqlens"],
            labels=None,
            use_cache=False,
        )
        hidden = out.logits[0]
        logits = model.lm_head(hidden[branch["target_positions"]])
        token_losses = F.cross_entropy(
            logits.float(), branch["target_labels"], reduction="none"
        )
        sums = torch.zeros(
            branch["num_entries"], device=token_losses.device, dtype=token_losses.dtype
        )
        counts = torch.zeros_like(sums)
        sums.scatter_add_(0, branch["target_groups"], token_losses)
        counts.scatter_add_(
            0, branch["target_groups"], torch.ones_like(token_losses)
        )
        if not _SHAPE_LOGGED:
            _SHAPE_LOGGED = True
            import torch.distributed as dist
            try:
                rank = dist.get_rank()
            except Exception:
                rank = 0
            if rank == 0:
                print(
                    f"[BC packed] hidden={tuple(hidden.shape)} "
                    f"target_logits={tuple(logits.shape)} "
                    f"entries={branch['num_entries']} "
                    f"tokens={branch['unpadded_tokens']}",
                    flush=True,
                )
        return sums / counts.clamp_min(1.0)

    ce_minus = branch_ce(packed["minus"])
    ce_ctl = branch_ce(packed["control"])
    if "full" in packed:
        ce_full = branch_ce(packed["full"])
    elif invariance_weight == 0:
        # Legacy two-branch BC. Use control as the reporting reference only.
        ce_full = ce_ctl
    else:
        raise ValueError("Stable BC requires a packed full-history branch")
    delta_target = ce_minus - ce_full
    delta_control = ce_ctl - ce_full
    gap = delta_target - delta_control
    objective_mode = packed.get("objective_mode", "relative")
    reference_ce = packed.get("ce_full_ref")
    if objective_mode in ("directional", "frozen_reference_directional"):
        # Direct sensitivity constraint: removing relevant evidence must make
        # z harder to predict.  Frozen-reference mode separately calibrates the
        # full and control branches so this directional term cannot drift.
        sensitivity = ce_minus - ce_full.detach()
        rank_losses = F.relu(margin - sensitivity)
        satisfied = (sensitivity.detach() >= margin).to(torch.float32)
    elif objective_mode == "relative":
        # Backward-compatible behavior for legacy packs.
        rank_losses = F.relu(margin - gap)
        satisfied = (gap.detach() >= margin).to(torch.float32)
    else:
        raise ValueError(f"Unknown BC objective_mode={objective_mode!r}")
    if objective_mode == "frozen_reference_directional":
        if reference_ce is None or reference_ce.shape != ce_full.shape:
            raise ValueError("Frozen-reference BC requires one reference CE per entry")
        reference_ce = reference_ce.to(device=ce_full.device, dtype=ce_full.dtype)
        # Both the full and matched-control branches are calibrated to the
        # immutable SFT teacher score.  Unlike stopgrad(student full), this
        # reference cannot drift between optimizer steps.
        full_anchor_losses = F.smooth_l1_loss(
            ce_full, reference_ce, reduction="none", beta=1.0
        )
        invariance_losses = F.smooth_l1_loss(
            ce_ctl, reference_ce, reduction="none", beta=1.0
        )
    else:
        reference_ce = ce_full.detach()
        full_anchor_losses = torch.zeros_like(ce_full)
        invariance_losses = F.smooth_l1_loss(
            ce_ctl, ce_full.detach(), reduction="none", beta=1.0
        )
    losses = (
        rank_losses
        + full_anchor_weight * full_anchor_losses
        + invariance_weight * invariance_losses
    )
    # Packs contain different numbers of pairs.  Normalize by the global pair
    # count so every (user, interest) contributes equally across all ranks.
    import torch.distributed as dist
    global_count = torch.tensor(float(losses.numel()), device=losses.device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        gradient_scale = dist.get_world_size() / global_count.clamp_min(1.0)
    else:
        gradient_scale = 1.0 / global_count.clamp_min(1.0)
    (bc_lambda * losses.sum() * gradient_scale).backward()
    invariant = (delta_control.detach().abs() <= control_epsilon).to(torch.float32)
    stats = {
        "loss_sum": losses.detach().sum(),
        "rank_loss_sum": rank_losses.detach().sum(),
        "full_anchor_loss_sum": full_anchor_losses.detach().sum(),
        "invariance_loss_sum": invariance_losses.detach().sum(),
        "reference_ce_sum": reference_ce.detach().sum(),
        "ce_full_sum": ce_full.detach().sum(),
        "ce_minus_sum": ce_minus.detach().sum(),
        "ce_ctl_sum": ce_ctl.detach().sum(),
        "delta_target_sum": delta_target.detach().sum(),
        "delta_control_sum": delta_control.detach().sum(),
        "gap_sum": gap.detach().sum(),
        "margin_satisfied_sum": satisfied.sum(),
        "control_invariant_sum": invariant.sum(),
        "count": torch.tensor(float(packed["num_entries"]), device=losses.device),
    }
    return stats["loss_sum"] / stats["count"], stats
