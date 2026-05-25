#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional

import torch
from hqq.core.quantize import BaseQuantizeConfig
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, TextStreamer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.build_model import OffloadConfig, QuantConfig, build_model
from src.expert_predictor import build_expert_predictor
from src.prefill_expert_prediction_logger import PrefillExpertPredictionLogger
from src.prefill_predictor_dataset_collector import PrefillPredictorDatasetCollector
from src.decode_expert_prediction_logger import DecodeExpertPredictionLogger
from src.decode_predictor_dataset_collector import DecodePredictorDatasetCollector
from src.routing_logger import DEFAULT_LOG_PATH, reset_routing_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mixtral offloading demo (repeatable script)")
    parser.add_argument("--model-name", default="mistralai/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument(
        "--quantized-model-name",
        default="lavawolfiee/Mixtral-8x7B-Instruct-v0.1-offloading-demo",
    )
    parser.add_argument(
        "--state-path",
        default=str(ROOT / "Mixtral-8x7B-Instruct-v0.1-offloading-demo"),
        help="Local directory for quantized weights",
    )
    parser.add_argument(
        "--offload-per-layer",
        type=int,
        choices=[4, 5],
        default=None,
        help="4 for >=24GB VRAM, 5 for ~12GB VRAM; auto-detected if omitted",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--prompt", default=None, help="Single prompt for non-interactive generation")
    parser.add_argument("--prompt-file", default=None, help="Path to prompts file (one prompt per line)")
    parser.add_argument(
        "--output-dir",
        default="/root/autodl-tmp/mixtral-offloading-logs",
        help="Directory to store generation outputs",
    )
    parser.add_argument(
        "--overwrite-log",
        action="store_true",
        help="When routing log enabled, truncate existing ROUTING_LOG_PATH before running",
    )
    parser.add_argument(
        "--append-routing-log",
        action="store_true",
        help="When routing log enabled, append to existing ROUTING_LOG_PATH",
    )
    parser.add_argument(
        "--enable-prefill-expert-predictor",
        action="store_true",
        help="Enable side-channel prefill expert prediction and accuracy logging",
    )
    parser.add_argument(
        "--predictor-checkpoint",
        default=None,
        help="Optional checkpoint path for expert predictor MLP",
    )
    parser.add_argument(
        "--save-prefill-prediction-details",
        action="store_true",
        help="Save per-token prediction details to JSONL",
    )
    parser.add_argument(
        "--collect-prefill-predictor-dataset",
        action="store_true",
        help="Collect prefill predictor training dataset (hidden state and future top2 labels)",
    )
    parser.add_argument(
        "--enable-decode-expert-predictor",
        action="store_true",
        help="Enable side-channel decode expert prediction and accuracy logging",
    )
    parser.add_argument(
        "--decode-predictor-checkpoint",
        default=None,
        help="Optional checkpoint path for decode expert predictor MLP",
    )
    parser.add_argument(
        "--save-decode-prediction-details",
        action="store_true",
        help="Save decode per-token prediction details to JSONL",
    )
    parser.add_argument(
        "--collect-decode-predictor-dataset",
        action="store_true",
        help="Collect decode predictor training dataset (hidden state and future top2 labels)",
    )
    parser.add_argument(
        "--decode-predictor-dataset-path",
        default="/root/autodl-tmp/decode_predictor_dataset.pt",
        help="Path to save collected decode predictor dataset (.pt)",
    )
    parser.add_argument(
        "--prefill-predictor-dataset-path",
        default="/root/autodl-tmp/prefill_predictor_dataset.pt",
        help="Path to save collected prefill predictor dataset (.pt)",
    )
    parser.add_argument(
        "--confidence-thresholds",
        default="0.0,0.3,0.5,0.7",
        help="Comma-separated confidence_sum_top2 thresholds for confidence-aware metrics",
    )
    return parser.parse_args()


def detect_offload_per_layer() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found. This script requires a GPU instance.")
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return 5 if total_gb < 20 else 4


def ensure_state(state_path: Path, quantized_model_name: str) -> None:
    if state_path.exists() and any(state_path.iterdir()):
        print(f"[Info] Reusing local weights: {state_path}")
        return
    state_path.mkdir(parents=True, exist_ok=True)
    print(f"[Info] Downloading quantized weights to: {state_path}")
    snapshot_download(repo_id=quantized_model_name, local_dir=str(state_path))


def build_quant_config() -> QuantConfig:
    attn_config = BaseQuantizeConfig(nbits=4, group_size=64, quant_zero=True, quant_scale=True)
    attn_config["scale_quant_params"]["group_size"] = 256
    ffn_config = BaseQuantizeConfig(nbits=2, group_size=16, quant_zero=True, quant_scale=True)
    return QuantConfig(ffn_config=ffn_config, attn_config=attn_config)


def _read_prompts(prompt_file: Path) -> List[str]:
    lines = [line.strip() for line in prompt_file.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _is_routing_log_enabled() -> bool:
    value = os.environ.get("ENABLE_ROUTING_LOG", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _prepare_routing_log(args: argparse.Namespace) -> None:
    if not _is_routing_log_enabled():
        return
    log_path = Path(os.environ.get("ROUTING_LOG_PATH", DEFAULT_LOG_PATH))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite_log and log_path.exists():
        log_path.unlink()
    os.environ["ROUTING_LOG_FILE_MODE"] = "a" if args.append_routing_log or args.overwrite_log else "a"


def _run_one_prompt(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    args: argparse.Namespace,
    run_id: Optional[str] = None,
    prefill_logger: Optional[PrefillExpertPredictionLogger] = None,
) -> str:
    if run_id is not None:
        os.environ["ROUTING_RUN_ID"] = run_id
        reset_routing_logger()
        if prefill_logger is not None:
            prefill_logger.start_prompt(run_id)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    user_entry = {"role": "user", "content": prompt}
    input_ids = tokenizer.apply_chat_template([user_entry], return_tensors="pt").to(device)
    attention_mask = torch.ones_like(input_ids)

    print(f"User: {prompt}")
    print("Mixtral: ", end="")
    result = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=None,
        streamer=streamer,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_hidden_states=True,
    )
    print("\n")

    generated_ids = result.sequences[0, input_ids.shape[1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text


def main() -> None:
    args = parse_args()
    if args.prompt and args.prompt_file:
        raise ValueError("Use either --prompt or --prompt-file, not both.")
    state_path = Path(args.state_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _prepare_routing_log(args)

    ensure_state(state_path, args.quantized_model_name)

    offload_per_layer = args.offload_per_layer or detect_offload_per_layer()
    device = torch.device("cuda:0")

    print(f"[Info] Using device: {device}")
    print(f"[Info] offload_per_layer={offload_per_layer}")

    config = AutoConfig.from_pretrained(args.quantized_model_name)
    num_experts = config.num_local_experts

    predictor = None
    prefill_logger = None
    dataset_collector = None
    decode_predictor = None
    decode_logger = None
    decode_dataset_collector = None
    if args.enable_prefill_expert_predictor:
        if args.predictor_checkpoint is None:
            print("[Warn] --predictor-checkpoint not provided. Using randomly initialized predictor.")
        predictor = build_expert_predictor(
            hidden_dim=config.hidden_size,
            num_experts=config.num_local_experts,
            checkpoint_path=args.predictor_checkpoint,
            device=device,
        )
        conf_thresholds = [float(x.strip()) for x in args.confidence_thresholds.split(",") if x.strip()]
        prefill_logger = PrefillExpertPredictionLogger(
            num_layers=config.num_hidden_layers,
            save_details=args.save_prefill_prediction_details,
            confidence_thresholds=conf_thresholds,
        )

    if args.collect_prefill_predictor_dataset:
        dataset_collector = PrefillPredictorDatasetCollector(
            num_layers=config.num_hidden_layers,
        )

    if args.enable_decode_expert_predictor:
        if args.decode_predictor_checkpoint is None:
            print("[Warn] --decode-predictor-checkpoint not provided. Using randomly initialized decode predictor.")
        decode_predictor = build_expert_predictor(
            hidden_dim=config.hidden_size,
            num_experts=config.num_local_experts,
            checkpoint_path=args.decode_predictor_checkpoint,
            device=device,
        )
        conf_thresholds = [float(x.strip()) for x in args.confidence_thresholds.split(",") if x.strip()]
        decode_logger = DecodeExpertPredictionLogger(
            num_layers=config.num_hidden_layers,
            save_details=args.save_decode_prediction_details,
            confidence_thresholds=conf_thresholds,
        )

    if args.collect_decode_predictor_dataset:
        decode_dataset_collector = DecodePredictorDatasetCollector(
            num_layers=config.num_hidden_layers,
        )

    offload_config = OffloadConfig(
        main_size=config.num_hidden_layers * (num_experts - offload_per_layer),
        offload_size=config.num_hidden_layers * offload_per_layer,
        buffer_size=4,
        offload_per_layer=offload_per_layer,
    )

    quant_config = build_quant_config()

    model = build_model(
        device=device,
        quant_config=quant_config,
        offload_config=offload_config,
        state_path=str(state_path),
        expert_predictor=predictor,
        prefill_prediction_logger=prefill_logger,
        prefill_dataset_collector=dataset_collector,
        decode_expert_predictor=decode_predictor,
        decode_prediction_logger=decode_logger,
        decode_dataset_collector=decode_dataset_collector,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)

    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        prompts = _read_prompts(prompt_path)
        if not prompts:
            raise ValueError(f"No prompts found in file: {prompt_path}")

        output_jsonl = output_dir / "generation_outputs.jsonl"
        with output_jsonl.open("w", encoding="utf-8") as fout:
            for idx, prompt in enumerate(prompts):
                run_id = f"{int(time.time())}-{os.getpid()}-pf{idx:04d}-{uuid.uuid4().hex[:8]}"
                if dataset_collector is not None:
                    dataset_collector.start_prompt(run_id)
                if decode_logger is not None:
                    decode_logger.start_prompt(run_id)
                if decode_dataset_collector is not None:
                    decode_dataset_collector.start_prompt(run_id)
                text = _run_one_prompt(
                    model,
                    tokenizer,
                    device,
                    prompt,
                    args,
                    run_id=run_id,
                    prefill_logger=prefill_logger,
                )
                record = {"run_id": run_id, "prompt_index": idx, "prompt": prompt, "response": text}
                fout.write(json.dumps(record, ensure_ascii=True) + "\n")
        print(f"[Info] Saved generations to: {output_jsonl}")

        if prefill_logger is not None:
            prefill_logger.print_summary()
            prefill_logger.save(output_dir)
            print(f"[Info] Saved predictor metrics to: {output_dir / 'prefill_predictor_metrics.json'}")
            if args.save_prefill_prediction_details:
                print(f"[Info] Saved predictor details to: {output_dir / 'prefill_predictor_details.jsonl'}")
        if dataset_collector is not None:
            dataset_path = Path(args.prefill_predictor_dataset_path)
            data = dataset_collector.save(dataset_path)
            print(f"[Info] Saved prefill predictor dataset to: {dataset_path}")
            dataset_collector.print_summary(data)
        if decode_logger is not None:
            decode_logger.print_summary()
            decode_logger.save(output_dir)
            print(f"[Info] Saved decode predictor metrics to: {output_dir / 'decode_predictor_metrics.json'}")
            if args.save_decode_prediction_details:
                print(f"[Info] Saved decode predictor details to: {output_dir / 'decode_predictor_details.jsonl'}")
        if decode_dataset_collector is not None:
            ds_path = Path(args.decode_predictor_dataset_path)
            ds = decode_dataset_collector.save(ds_path)
            print(f"[Info] Saved decode predictor dataset to: {ds_path}")
            decode_dataset_collector.print_summary(ds)
        return

    if args.prompt:
        run_id = f"{int(time.time())}-{os.getpid()}-single-{uuid.uuid4().hex[:8]}"
        if dataset_collector is not None:
            dataset_collector.start_prompt(run_id)
        if decode_logger is not None:
            decode_logger.start_prompt(run_id)
        if decode_dataset_collector is not None:
            decode_dataset_collector.start_prompt(run_id)
        text = _run_one_prompt(
            model,
            tokenizer,
            device,
            args.prompt,
            args,
            run_id=run_id,
            prefill_logger=prefill_logger,
        )
        output_txt = output_dir / "generation_single.txt"
        output_txt.write_text(text + "\n", encoding="utf-8")
        print(f"[Info] Saved generation to: {output_txt}")

        if prefill_logger is not None:
            prefill_logger.print_summary()
            prefill_logger.save(output_dir)
            print(f"[Info] Saved predictor metrics to: {output_dir / 'prefill_predictor_metrics.json'}")
            if args.save_prefill_prediction_details:
                print(f"[Info] Saved predictor details to: {output_dir / 'prefill_predictor_details.jsonl'}")
        if dataset_collector is not None:
            dataset_path = Path(args.prefill_predictor_dataset_path)
            data = dataset_collector.save(dataset_path)
            print(f"[Info] Saved prefill predictor dataset to: {dataset_path}")
            dataset_collector.print_summary(data)
        if decode_logger is not None:
            decode_logger.print_summary()
            decode_logger.save(output_dir)
            print(f"[Info] Saved decode predictor metrics to: {output_dir / 'decode_predictor_metrics.json'}")
            if args.save_decode_prediction_details:
                print(f"[Info] Saved decode predictor details to: {output_dir / 'decode_predictor_details.jsonl'}")
        if decode_dataset_collector is not None:
            ds_path = Path(args.decode_predictor_dataset_path)
            ds = decode_dataset_collector.save(ds_path)
            print(f"[Info] Saved decode predictor dataset to: {ds_path}")
            decode_dataset_collector.print_summary(ds)
        return

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print("[Info] Ready. Commands: /reset to clear history, /exit to quit.")
    past_key_values = None
    turn_index = 0
    while True:
        user_input = input("User: ").strip()
        if not user_input:
            continue
        if user_input in {"/exit", "exit", "quit"}:
            print("[Info] Bye.")
            break
        if user_input == "/reset":
            past_key_values = None
            print("[Info] Context reset.")
            continue

        if past_key_values is None:
            run_id = f"{int(time.time())}-{os.getpid()}-chat{turn_index:04d}-{uuid.uuid4().hex[:8]}"
            if prefill_logger is not None:
                prefill_logger.start_prompt(run_id)
            if dataset_collector is not None:
                dataset_collector.start_prompt(run_id)
            if decode_logger is not None:
                decode_logger.start_prompt(run_id)
            if decode_dataset_collector is not None:
                decode_dataset_collector.start_prompt(run_id)

        user_entry = {"role": "user", "content": user_input}
        input_ids = tokenizer.apply_chat_template([user_entry], return_tensors="pt").to(device)
        if past_key_values is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            seq_len = input_ids.size(1) + past_key_values[0][0][0].size(1)
            attention_mask = torch.ones([1, seq_len - 1], dtype=torch.int, device=device)
        print("Mixtral: ", end="")
        result = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            streamer=streamer,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_hidden_states=True,
        )
        print("\n")
        past_key_values = result["past_key_values"]
        turn_index += 1

    if prefill_logger is not None:
        prefill_logger.print_summary()
        prefill_logger.save(output_dir)
        print(f"[Info] Saved predictor metrics to: {output_dir / 'prefill_predictor_metrics.json'}")
        if args.save_prefill_prediction_details:
            print(f"[Info] Saved predictor details to: {output_dir / 'prefill_predictor_details.jsonl'}")
    if dataset_collector is not None:
        dataset_path = Path(args.prefill_predictor_dataset_path)
        data = dataset_collector.save(dataset_path)
        print(f"[Info] Saved prefill predictor dataset to: {dataset_path}")
        dataset_collector.print_summary(data)
    if decode_logger is not None:
        decode_logger.print_summary()
        decode_logger.save(output_dir)
        print(f"[Info] Saved decode predictor metrics to: {output_dir / 'decode_predictor_metrics.json'}")
        if args.save_decode_prediction_details:
            print(f"[Info] Saved decode predictor details to: {output_dir / 'decode_predictor_details.jsonl'}")
    if decode_dataset_collector is not None:
        ds_path = Path(args.decode_predictor_dataset_path)
        ds = decode_dataset_collector.save(ds_path)
        print(f"[Info] Saved decode predictor dataset to: {ds_path}")
        decode_dataset_collector.print_summary(ds)


if __name__ == "__main__":
    main()
