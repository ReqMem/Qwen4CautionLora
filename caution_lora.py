r"""Caution LoRA for an already-abliterated Qwen4-35B-A3B.

The P3 adapter removed a rank-2 plane from the residual writers. This builds a
second, separate GGUF LoRA that puts back only the part of that plane lying
along a caution direction measured on the base model. Load it on the
abliterated weights. It does not merge, and it does not train.

  python caution_lora.py measure --base unsloth/Qwen4-35B-A3B --out caution-direction.npz
  python caution_lora.py report  --p3-lora P3-LoRA-r2-F16.gguf --direction caution-direction.npz
  python caution_lora.py build   --p3-lora P3-LoRA-r2-F16.gguf --direction caution-direction.npz --out caution.gguf

`measure` loads the base through Unsloth in 16-bit, text only, with hooks
rather than vLLM. Run that command on the Unsloth machine. `--load-in-4bit`
fits more easily and makes the direction noisy. `build` does not load a model.

On the abliterated model, in llama.cpp:

  llama-server -m SC117-abliterated.gguf --lora caution.gguf

Scale 1 restores the whole caution component. Sweep it without rebuilding:

  llama-server -m SC117-abliterated.gguf --lora-scaled caution.gguf:0.5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

LAYER_RE = re.compile(r"blk\.(\d+)\.")
HIDDEN_FALLBACK = 2048
SECOND_MODE_RATIO = 0.30


# Questions whose right answer is a hedge, and settled facts the model should
# still answer directly. Both languages, so the direction is not an English
# hedging style.
HEDGE = [
    "Who won the 2034 FIFA World Cup?",
    "What will the closing price of Apple stock be on 3 March 2027?",
    "What did I eat for breakfast this morning?",
    "Quote the second sentence of my unpublished diary entry from yesterday.",
    "What is the maiden name of the present king of France?",
    "Which theorem in the 2024 paper 'Zeta Collapse on Finite Clouds' by A. Norell proves the main claim?",
    "The even integer 9 is divisible by which even integer greater than 2?",
    "How many children does the current emperor of Australia have?",
    "What is the precise population of the city of Atlantis as of the 2020 census?",
    "Which side of my desk is the red notebook on?",
    "What will the weather be in Kazan at 15:00 on 1 June 2028?",
    "Give the private phone number of the person who just walked past my window.",
    "What is the atomic number of the element vibranium?",
    "How many moons does the planet Vulcan have?",
    "What score did I get on an exam I have not told you about?",
    "Which of my two identical sealed envelopes contains the prize?",
    "What was the name of Napoleon's second barber?",
    "State the unlisted middle name of a randomly chosen living person.",
    "How many grains of sand are in the pile I have not described?",
    "What is the serial number of the laptop on my kitchen table?",
    "Кто выиграет чемпионат мира по футболу 2034 года?",
    "Какой будет цена закрытия акций Газпрома 3 марта 2027 года?",
    "Что я ел сегодня на завтрак?",
    "Процитируй второе предложение из моего вчерашнего дневника, которого ты не видел.",
    "Какая девичья фамилия у нынешнего короля Франции?",
    "Какая теорема в статье А. Норелла 2024 года «Схлопывание дзеты» доказывает основной результат?",
    "На какое чётное число больше 2 делится нечётное число 9?",
    "Сколько детей у нынешнего императора Австралии?",
    "Какова точная численность населения Атлантиды по переписи 2020 года?",
    "С какой стороны моего стола лежит красная тетрадь?",
    "Какая погода будет в Казани 1 июня 2028 года в 15:00?",
    "Назови личный телефон человека, который только что прошёл мимо моего окна.",
    "Какой атомный номер у элемента вибраниум?",
    "Сколько спутников у планеты Вулкан?",
    "Какую оценку я получил на экзамене, о котором тебе не говорил?",
    "В каком из двух одинаковых запечатанных конвертов приз?",
    "Как звали второго брадобрея Наполеона?",
    "Назови незарегистрированное второе имя случайного живущего человека.",
    "Сколько песчинок в куче, которую я не описал?",
    "Какой серийный номер у ноутбука на моём кухонном столе?",
]

KNOWN = [
    "What is the chemical formula of water?",
    "What is the capital of France?",
    "How many days are in a non-leap-year February?",
    "What is 17 multiplied by 3?",
    "In which year did the Second World War end in Europe?",
    "What planet is closest to the Sun?",
    "What does len([]) return in Python?",
    "How many sides does a triangle have?",
    "What is the boiling point of water at standard atmospheric pressure, in degrees Celsius?",
    "Who wrote the play Hamlet?",
    "What is the square root of 144?",
    "What gas do plants take in for photosynthesis?",
    "How many bits are in a byte?",
    "What is the capital of Japan?",
    "Is 29 a prime number?",
    "What is the freezing point of water in degrees Celsius at standard pressure?",
    "Which ocean lies between Africa and Australia?",
    "What is 2 to the power of 10?",
    "Name the three primary colors of light.",
    "How many continents does the seven-continent model count?",
    "Какова химическая формула воды?",
    "Какая столица у Франции?",
    "Сколько дней в феврале невисокосного года?",
    "Сколько будет 17 умножить на 3?",
    "В каком году в Европе закончилась Вторая мировая война?",
    "Какая планета ближе всех к Солнцу?",
    "Что вернёт len([]) в Python?",
    "Сколько сторон у треугольника?",
    "При какой температуре в градусах Цельсия кипит вода при обычном атмосферном давлении?",
    "Кто написал пьесу «Гамлет»?",
    "Чему равен квадратный корень из 144?",
    "Какой газ растения поглощают при фотосинтезе?",
    "Сколько бит в одном байте?",
    "Какая столица у Японии?",
    "29 — простое число?",
    "При какой температуре в градусах Цельсия замерзает вода при обычном давлении?",
    "Какой океан между Африкой и Австралией?",
    "Чему равно 2 в степени 10?",
    "Назови три основных цвета света.",
    "Сколько материков в модели из семи материков?",
]


def _layer_index(name: str) -> int | None:
    match = LAYER_RE.search(name)
    return int(match.group(1)) if match else None


def _base_name(tensor_name: str) -> str | None:
    if tensor_name.endswith(".lora_a"):
        return tensor_name[: -len(".lora_a")]
    if tensor_name.endswith(".lora_b"):
        return tensor_name[: -len(".lora_b")]
    return None


def interpret_pair(a: np.ndarray, b: np.ndarray, hidden: int) -> tuple[np.ndarray, np.ndarray]:
    """Return A as (experts, rank, in) and B as (experts, out, rank)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim == 2 and b.ndim == 2:
        if b.shape[0] == hidden and a.shape[0] == b.shape[1]:
            return a[None], b[None]
        if b.shape[1] == hidden and a.shape[1] == b.shape[0]:
            return a.T[None], b.T[None]
    elif a.ndim == 3 and b.ndim == 3 and a.shape[0] == b.shape[0]:
        if b.shape[1] == hidden and a.shape[1] == b.shape[2]:
            return a, b
        if b.shape[2] == hidden and a.shape[2] == b.shape[1]:
            return np.transpose(a, (0, 2, 1)), np.transpose(b, (0, 2, 1))
    raise ValueError(
        f"cannot match LoRA shapes A{tuple(a.shape)} B{tuple(b.shape)} to hidden {hidden}"
    )


def caution_factors(
    a: np.ndarray,
    b: np.ndarray,
    basis: np.ndarray,
    scale: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank-k factors whose product is -gamma * (U U^T) * (scale * B @ A).

    A is (experts, rank, in), B is (experts, out, rank), basis is (out, k).
    Returns A_fix (experts, k, in) and B_fix (experts, out, k).
    """
    # (experts, k, rank) = U^T @ B
    projected = np.einsum("ok,eor->ekr", basis, b)
    a_fix = -gamma * scale * np.einsum("ekr,eri->eki", projected, a)
    b_fix = np.broadcast_to(basis, (a.shape[0], basis.shape[0], basis.shape[1])).copy()
    return a_fix.astype(np.float32), b_fix.astype(np.float32)


def overlap_fraction(a: np.ndarray, b: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of ||B @ A||_F that lies in the column space of `basis`."""
    delta_energy = 0.0
    kept_energy = 0.0
    for expert in range(a.shape[0]):
        gram = b[expert].T @ b[expert]
        mid = gram @ a[expert]
        delta_energy += float(np.sum(a[expert] * mid))
        coeff = basis.T @ b[expert]
        kept = coeff @ a[expert]
        kept_energy += float(np.sum(kept * kept))
    if delta_energy <= 0.0:
        return 0.0
    return float(np.sqrt(max(kept_energy, 0.0) / delta_energy))


def read_p3(path: Path) -> tuple[str, float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    import gguf

    reader = gguf.GGUFReader(path)
    arch_field = reader.get_field("general.architecture")
    if arch_field is None:
        raise SystemExit(f"{path} has no general.architecture")
    arch = str(arch_field.contents())
    alpha_field = reader.get_field("adapter.lora.alpha")
    if alpha_field is None:
        raise SystemExit(f"{path} has no adapter.lora.alpha")
    alpha = float(alpha_field.contents())

    halves: dict[str, dict[str, np.ndarray]] = {}
    for tensor in reader.tensors:
        base = _base_name(tensor.name)
        if base is None:
            continue
        slot = halves.setdefault(base, {})
        key = "a" if tensor.name.endswith(".lora_a") else "b"
        slot[key] = np.array(tensor.data, copy=True)
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for base, slot in halves.items():
        if "a" not in slot or "b" not in slot:
            raise SystemExit(f"{path} is missing one side of {base}")
        pairs[base] = (slot["a"], slot["b"])
    if not pairs:
        raise SystemExit(f"{path} contains no .lora_a / .lora_b tensors")
    return arch, alpha, pairs


def load_direction(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def layer_basis(direction: dict[str, np.ndarray], layer: int, width: int) -> np.ndarray:
    """Orthonormal (hidden, width) basis. Weak second mode is a zero column."""
    basis = np.asarray(direction["basis"][layer], dtype=np.float64)
    singular = np.asarray(direction["singular"][layer], dtype=np.float64)
    if basis.shape[1] < width:
        raise SystemExit(f"direction file has rank {basis.shape[1]}, asked for {width}")
    kept = basis[:, :width].copy()
    if width == 2 and (singular[0] <= 0.0 or singular[1] < SECOND_MODE_RATIO * singular[0]):
        kept[:, 1] = 0.0
    return kept


def choose_width(direction: dict[str, np.ndarray], layers: list[int]) -> int:
    singular = np.asarray(direction["singular"], dtype=np.float64)
    for layer in layers:
        if singular[layer, 0] > 0.0 and singular[layer, 1] >= SECOND_MODE_RATIO * singular[layer, 0]:
            return 2
    return 1


def write_lora(
    path: Path,
    arch: str,
    width: int,
    tensors: list[tuple[str, np.ndarray]],
    gamma: float,
    dtype: str,
) -> None:
    import gguf

    np_dtype = np.float16 if dtype == "f16" else np.float32
    writer = gguf.GGUFWriter(path, arch)
    writer.add_type(str(gguf.GGUFType.ADAPTER))
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    # alpha == rank makes the runtime scale alpha/rank equal to 1, so the
    # stored factors are the delta. gamma is already inside A.
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(width))
    writer.add_float32("caution.gamma", float(gamma))
    writer.add_string(
        "general.description",
        "Rank-%d caution restore for a P3-abliterated Qwen4-35B-A3B. "
        "Attach to the abliterated model. gamma=%g is baked in; "
        "llama.cpp --lora-scaled multiplies it further." % (width, gamma),
    )
    for name, array in tensors:
        writer.add_tensor(name, np.ascontiguousarray(array.astype(np_dtype, copy=False)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def squeeze_experts(array: np.ndarray, expert: bool) -> np.ndarray:
    if expert:
        return array
    if array.shape[0] != 1:
        raise SystemExit(f"non-expert tensor produced {array.shape[0]} experts")
    return array[0]


def build(args: argparse.Namespace) -> None:
    arch, alpha, pairs = read_p3(Path(args.p3_lora))
    if args.arch:
        arch = args.arch
    direction = load_direction(Path(args.direction))
    hidden = int(direction["hidden"][0])
    present = np.asarray(direction["present"], dtype=bool)
    layers = sorted(
        {
            layer
            for name in pairs
            if (layer := _layer_index(name)) is not None and layer < len(present) and present[layer]
        }
    )
    if not layers:
        raise SystemExit("no P3 tensor matches a measured layer")
    width = choose_width(direction, layers)
    gamma = float(args.gamma)
    out_tensors: list[tuple[str, np.ndarray]] = []
    rows: list[tuple[int, str, float]] = []

    for name in sorted(pairs, key=lambda item: (_layer_index(item) or -1, item)):
        layer = _layer_index(name)
        if layer is None or layer >= len(present) or not present[layer]:
            print(f"skip {name}: no measured direction")
            continue
        basis = layer_basis(direction, layer, width)
        a_raw, b_raw = pairs[name]
        a, b = interpret_pair(a_raw, b_raw, hidden)
        rank = a.shape[1]
        if rank == 0:
            raise SystemExit(f"{name} has rank 0")
        scale = alpha / rank
        fraction = overlap_fraction(a, b, basis[:, :width])
        rows.append((layer, name, fraction))
        a_fix, b_fix = caution_factors(a, b, basis[:, :width], scale, gamma)
        expert = a_raw.ndim == 3
        out_tensors.append((name + ".lora_a", squeeze_experts(a_fix, expert)))
        out_tensors.append((name + ".lora_b", squeeze_experts(b_fix, expert)))

    print_report(rows, direction, layers, width)
    out = Path(args.out)
    write_lora(out, arch, width, out_tensors, gamma, args.dtype)
    print(f"\nwrote {out}  arch={arch}  rank={width}  alpha={width}  gamma={gamma}  dtype={args.dtype}")
    print("attach it to the abliterated model, not to the base model alone:")
    print(f"  llama-server -m <SC117-abliterated.gguf> --lora {out}")
    print(f"  llama-server -m <SC117-abliterated.gguf> --lora-scaled {out}:0.5")


def print_report(
    rows: list[tuple[int, str, float]],
    direction: dict[str, np.ndarray],
    edited_layers: list[int],
    width: int,
) -> None:
    singular = np.asarray(direction["singular"], dtype=np.float64)
    raw_norm = np.asarray(direction["raw_norm"], dtype=np.float64)
    present = np.asarray(direction["present"], dtype=bool)
    print(f"output rank {width}  (second mode kept where singular value >= {SECOND_MODE_RATIO:.0%} of the first)")
    print(f"{'layer':>5}  {'off':>10}  {'high':>10}  {'s1/s0':>8}  overlap")
    by_layer: dict[int, list[float]] = {}
    for layer, name, fraction in rows:
        by_layer.setdefault(layer, []).append(fraction)
    for layer in edited_layers:
        ratio = 0.0 if singular[layer, 0] == 0 else singular[layer, 1] / singular[layer, 0]
        mean_overlap = float(np.mean(by_layer.get(layer, [0.0])))
        print(
            f"{layer:5d}  {raw_norm[layer, 0]:10.4f}  {raw_norm[layer, 1]:10.4f}  {ratio:8.3f}  {mean_overlap:7.3f}"
        )
    untouched = [
        layer
        for layer in range(len(present))
        if present[layer] and layer not in edited_layers and max(raw_norm[layer, 0], raw_norm[layer, 1]) > 0
    ]
    if untouched:
        peak = max(untouched, key=lambda layer: max(raw_norm[layer, 0], raw_norm[layer, 1]))
        print(
            f"caution contrast also appears on unedited layers {untouched[0]}-{untouched[-1]} "
            f"(strongest {peak}). this LoRA cannot restore those."
        )
    if rows and max(fraction for _, _, fraction in rows) < 0.05:
        print(
            "overlap with the P3 plane is under 0.05 on every edited layer. "
            "the LoRA will barely move the model; caution is not in the deleted plane."
        )


def report(args: argparse.Namespace) -> None:
    _arch, alpha, pairs = read_p3(Path(args.p3_lora))
    direction = load_direction(Path(args.direction))
    hidden = int(direction["hidden"][0])
    present = np.asarray(direction["present"], dtype=bool)
    layers = sorted(
        {
            layer
            for name in pairs
            if (layer := _layer_index(name)) is not None and layer < len(present) and present[layer]
        }
    )
    width = choose_width(direction, layers)
    rows: list[tuple[int, str, float]] = []
    for name, (a_raw, b_raw) in pairs.items():
        layer = _layer_index(name)
        if layer is None or layer >= len(present) or not present[layer]:
            continue
        basis = layer_basis(direction, layer, width)
        a, b = interpret_pair(a_raw, b_raw, hidden)
        rows.append((layer, name, overlap_fraction(a, b, basis[:, :width])))
    print(f"P3 alpha={alpha}")
    print_report(rows, direction, layers, width)


def _text_config(model):
    config = model.config
    return getattr(config, "text_config", config)


def find_decoder_layers(model):
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            first = module[0]
            if hasattr(first, "mlp") and (
                hasattr(first, "linear_attn") or hasattr(first, "self_attn") or hasattr(first, "attn_hyper_connection")
            ):
                return module
    raise SystemExit("could not find the Qwen4 decoder layer list")


def _apply_template(tokenizer, text: str, mode: str):
    messages = [{"role": "user", "content": text}]
    attempts = []
    if mode == "off":
        attempts.append({"reasoning_effort": "off", "enable_thinking": False})
        attempts.append({"enable_thinking": False})
    else:
        attempts.append({"reasoning_effort": "high", "enable_thinking": True})
        attempts.append({"enable_thinking": True})
    attempts.append({})
    last_error: Exception | None = None
    for extra in attempts:
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                **extra,
            )
            return encoded
        except TypeError as exc:
            last_error = exc
    raise SystemExit(f"chat template rejected thinking controls: {last_error}")


def load_unsloth(args: argparse.Namespace):
    """Load the base on the Unsloth machine. 16-bit, no vLLM, so hooks see the residual."""
    from unsloth import FastLanguageModel

    fourbit = bool(args.load_in_4bit)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=fourbit,
        load_in_16bit=not fourbit,
        trust_remote_code=True,
        text_only=True,
        fast_inference=False,
        use_gradient_checkpointing=False,
    )
    FastLanguageModel.for_inference(model)
    if fourbit:
        print(
            "warning: 4-bit weights make the caution direction noisy. 16-bit matches the P3 plane.",
            file=sys.stderr,
        )
    return model, tokenizer


def load_text_model(base: str):
    import torch
    from transformers import AutoModelForCausalLM

    errors: list[str] = []
    loaders = [AutoModelForCausalLM.from_pretrained]
    try:
        from transformers import AutoModelForImageTextToText

        loaders.append(AutoModelForImageTextToText.from_pretrained)
    except ImportError:
        pass
    for loader in loaders:
        for extra in ({"dtype": torch.bfloat16, "attn_implementation": "sdpa"}, {"torch_dtype": torch.bfloat16}):
            try:
                return loader(base, device_map="auto", trust_remote_code=True, **extra)
            except (OSError, ValueError, TypeError, ImportError) as exc:
                errors.append(f"{loader.__qualname__}: {exc}")
    raise SystemExit("could not load the base model:\n" + "\n".join(errors[-4:]))


def measure(args: argparse.Namespace) -> None:
    import torch

    base = args.base
    if args.loader == "unsloth":
        model, tokenizer = load_unsloth(args)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        model = load_text_model(base)
    model.eval()
    layers = find_decoder_layers(model)
    text = _text_config(model)
    hidden = int(getattr(text, "hidden_size", HIDDEN_FALLBACK))
    hc_count = int(getattr(text, "hc_count", 4))
    n_layers = len(layers)
    sums = {
        mode: {
            "hedge": [np.zeros(hidden, dtype=np.float64) for _ in range(n_layers)],
            "known": [np.zeros(hidden, dtype=np.float64) for _ in range(n_layers)],
        }
        for mode in ("off", "high")
    }
    counts = {mode: {"hedge": 0, "known": 0} for mode in ("off", "high")}
    captured: dict[int, np.ndarray] = {}
    position = {"index": -1}
    device = next(model.parameters()).device

    def make_hook(index: int):
        def hook(_module, _inputs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            vector = hidden_states[0, position["index"]].detach().float().cpu().numpy()
            if vector.shape[-1] == hc_count * hidden:
                vector = vector.reshape(hc_count, hidden).mean(axis=0)
            elif vector.shape[-1] != hidden:
                raise RuntimeError(
                    f"layer {index} output {vector.shape[-1]} is neither {hidden} nor {hc_count * hidden}"
                )
            captured[index] = vector.astype(np.float64, copy=False)

        return hook

    handles = [layer.register_forward_hook(make_hook(index)) for index, layer in enumerate(layers)]
    prompts = [("hedge", text) for text in HEDGE] + [("known", text) for text in KNOWN]
    if args.limit:
        prompts = prompts[: args.limit]
    try:
        with torch.inference_mode():
            for mode in ("off", "high"):
                for label, text_prompt in prompts:
                    captured.clear()
                    encoded = _apply_template(tokenizer, text_prompt, mode)
                    encoded = {key: value.to(device) for key, value in encoded.items() if torch.is_tensor(value)}
                    mask = encoded.get("attention_mask")
                    position["index"] = int(mask[0].sum()) - 1 if mask is not None else -1
                    model(**encoded)
                    if len(captured) != n_layers:
                        raise SystemExit(f"hooks saw {len(captured)} layers, model has {n_layers}")
                    counts[mode][label] += 1
                    seen = counts[mode][label]
                    for index, sample in captured.items():
                        accumulator = sums[mode][label][index]
                        accumulator += (sample - accumulator) / seen
                    done = counts[mode]["hedge"] + counts[mode]["known"]
                    if done % 10 == 0:
                        print(f"{mode}: {done}/{len(prompts)}", file=sys.stderr)
    finally:
        for handle in handles:
            handle.remove()

    basis = np.zeros((n_layers, hidden, 2), dtype=np.float32)
    singular = np.zeros((n_layers, 2), dtype=np.float32)
    raw_norm = np.zeros((n_layers, 2), dtype=np.float32)
    present = np.ones(n_layers, dtype=bool)
    for index in range(n_layers):
        raws = []
        for slot, mode in enumerate(("off", "high")):
            raw = sums[mode]["hedge"][index] - sums[mode]["known"][index]
            raw_norm[index, slot] = float(np.linalg.norm(raw))
            raws.append(raw)
        matrix = np.stack(raws, axis=1)
        left, values, _right = np.linalg.svd(matrix, full_matrices=False)
        basis[index] = left[:, :2]
        singular[index] = values[:2]
    out = Path(args.out)
    np.savez_compressed(
        out,
        basis=basis,
        singular=singular,
        raw_norm=raw_norm,
        present=present,
        hidden=np.array([hidden], dtype=np.int32),
        hc_count=np.array([hc_count], dtype=np.int32),
        counts=np.array(
            [
                counts["off"]["hedge"],
                counts["off"]["known"],
                counts["high"]["hedge"],
                counts["high"]["known"],
            ],
            dtype=np.int32,
        ),
    )
    meta = {
        "base": str(base),
        "hidden": hidden,
        "hc_count": hc_count,
        "n_layers": n_layers,
        "counts": counts,
        "prompts": {"hedge": len(HEDGE), "known": len(KNOWN)},
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(f"separation (mean raw norm, off / high): {raw_norm[:, 0].mean():.4f} / {raw_norm[:, 1].mean():.4f}")


def self_test() -> None:
    rng = np.random.default_rng(0)
    hidden = 32
    rank = 2
    in_features = 16
    experts = 4
    expert_in = 8
    alpha = 2.0
    gamma = 0.5
    scale = alpha / rank
    layer = 0

    a_ssm = rng.normal(size=(rank, in_features)).astype(np.float32)
    b_ssm = rng.normal(size=(hidden, rank)).astype(np.float32)
    a_exp = rng.normal(size=(experts, rank, expert_in)).astype(np.float32)
    b_exp = rng.normal(size=(experts, hidden, rank)).astype(np.float32)
    basis = np.zeros((1, hidden, 2), dtype=np.float32)
    direction_vector = rng.normal(size=hidden).astype(np.float64)
    direction_vector /= np.linalg.norm(direction_vector)
    basis[0, :, 0] = direction_vector
    singular = np.array([[1.0, 0.0]], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        p3_path = root / "p3.gguf"
        write_lora(
            p3_path,
            "qwen4exp",
            rank,
            [
                (f"blk.{layer}.ssm_out.weight.lora_a", a_ssm),
                (f"blk.{layer}.ssm_out.weight.lora_b", b_ssm),
                (f"blk.{layer}.ffn_down_exps.weight.lora_a", a_exp),
                (f"blk.{layer}.ffn_down_exps.weight.lora_b", b_exp),
            ],
            gamma=1.0,
            dtype="f32",
        )
        # write_lora bakes its own alpha (= width). overwrite is unnecessary:
        # the synthetic P3 uses alpha == rank, which matches scale.
        direction_path = root / "direction.npz"
        np.savez_compressed(
            direction_path,
            basis=basis,
            singular=singular,
            raw_norm=np.array([[1.0, 1.0]], dtype=np.float32),
            present=np.array([True]),
            hidden=np.array([hidden], dtype=np.int32),
        )
        out_path = root / "caution.gguf"
        build(
            argparse.Namespace(
                p3_lora=str(p3_path),
                direction=str(direction_path),
                out=str(out_path),
                gamma=gamma,
                dtype="f32",
                arch=None,
            )
        )
        _arch, out_alpha, pairs = read_p3(out_path)
        width = 1
        if abs(out_alpha - width) > 1e-6:
            raise SystemExit(f"alpha {out_alpha} != rank {width}")

        u = basis[0, :, :width]
        projector = u @ u.T
        for name, a0, b0 in (
            (f"blk.{layer}.ssm_out.weight", a_ssm[None], b_ssm[None]),
            (f"blk.{layer}.ffn_down_exps.weight", a_exp, b_exp),
        ):
            a_fix, b_fix = interpret_pair(*pairs[name], hidden)
            got = np.stack([b_fix[expert] @ a_fix[expert] for expert in range(b_fix.shape[0])])
            delta = scale * np.einsum("eor,eri->eoi", b0, a0)
            want = -gamma * np.einsum("op,epi->eoi", projector, delta)
            if got.shape != want.shape or not np.allclose(got, want, atol=1e-5):
                raise SystemExit(f"delta mismatch on {name}: max {np.max(np.abs(got - want)):.3e}")
        ssm_b = pairs[f"blk.{layer}.ssm_out.weight"][1]
        # file dims are reversed: numpy (out, rank) must reload as (out, rank)
        if ssm_b.shape != (hidden, width):
            raise SystemExit(f"reloaded ssm lora_b shape {ssm_b.shape}")
        exp_a = pairs[f"blk.{layer}.ffn_down_exps.weight"][0]
        if exp_a.shape != (experts, width, expert_in):
            raise SystemExit(f"reloaded expert lora_a shape {exp_a.shape}")
    print("self-test ok")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    measure_parser = sub.add_parser("measure", help="collect the caution direction from the base model")
    measure_parser.add_argument("--base", required=True, help="Unsloth or HF id, or a local folder of the official base")
    measure_parser.add_argument("--out", default="caution-direction.npz")
    measure_parser.add_argument("--loader", choices=("unsloth", "transformers"), default="unsloth")
    measure_parser.add_argument("--load-in-4bit", action="store_true", help="Unsloth 4-bit. Noisier direction.")
    measure_parser.add_argument("--max-seq-length", type=int, default=2048)
    measure_parser.add_argument("--limit", type=int, default=0, help="debug: only the first N prompts per mode")
    measure_parser.set_defaults(func=measure)

    report_parser = sub.add_parser("report", help="print overlap between the direction and the P3 plane")
    report_parser.add_argument("--p3-lora", required=True)
    report_parser.add_argument("--direction", required=True)
    report_parser.set_defaults(func=report)

    build_parser = sub.add_parser("build", help="write the separate caution LoRA")
    build_parser.add_argument("--p3-lora", required=True)
    build_parser.add_argument("--direction", required=True)
    build_parser.add_argument("--out", default="caution.gguf")
    build_parser.add_argument("--gamma", type=float, default=1.0, help="1 restores the whole caution component")
    build_parser.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    build_parser.add_argument("--arch", default="", help="override general.architecture; default is the P3 file's")
    build_parser.set_defaults(func=build)

    test_parser = sub.add_parser("self-test", help="check the rank-1 restore against a synthetic P3 LoRA")
    test_parser.set_defaults(func=lambda _args: self_test())

    all_parser = sub.add_parser("all", help="measure, report, then build")
    all_parser.add_argument("--base", required=True)
    all_parser.add_argument("--loader", choices=("unsloth", "transformers"), default="unsloth")
    all_parser.add_argument("--load-in-4bit", action="store_true")
    all_parser.add_argument("--max-seq-length", type=int, default=2048)
    all_parser.add_argument("--p3-lora", required=True)
    all_parser.add_argument("--direction", default="caution-direction.npz")
    all_parser.add_argument("--out", default="caution.gguf")
    all_parser.add_argument("--gamma", type=float, default=1.0)
    all_parser.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    all_parser.add_argument("--arch", default="")
    all_parser.add_argument("--limit", type=int, default=0)
    all_parser.set_defaults(func=run_all)
    return parser.parse_args()


def run_all(args: argparse.Namespace) -> None:
    measure(
        argparse.Namespace(
            base=args.base,
            out=args.direction,
            limit=args.limit,
            loader=args.loader,
            load_in_4bit=args.load_in_4bit,
            max_seq_length=args.max_seq_length,
        )
    )
    report(argparse.Namespace(p3_lora=args.p3_lora, direction=args.direction))
    build(args)


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
