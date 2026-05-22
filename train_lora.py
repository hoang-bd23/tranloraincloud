from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
try:
    from diffusers.models.attention_processor import AttnProcsLayers
except Exception:  # fallback for older/newer diffusers without AttnProcsLayers
    AttnProcsLayers = None
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer, get_scheduler

try:
    from diffusers.models.attention_processor import LoRAAttnProcessor2_0 as LoRAAttnProcessor
except ImportError:  # pragma: no cover - fallback for older diffusers builds
    from diffusers.models.attention_processor import LoRAAttnProcessor

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Sample:
    image_path: Optional[Path] = None
    caption: str = ""
    latents: Optional[torch.Tensor] = None
    input_ids: Optional[torch.Tensor] = None


class ImageCaptionDataset(Dataset):
    def __init__(
        self,
        image_paths: List[Path],
        tokenizer: CLIPTokenizer,
        resolution: int,
        caption_extension: str,
        fallback_prompt: str,
        random_flip: bool,
    ) -> None:
        self.image_paths = image_paths
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.caption_extension = caption_extension
        self.fallback_prompt = fallback_prompt
        self.transform = self._build_transform(random_flip)

    def _build_transform(self, random_flip: bool) -> transforms.Compose:
        transform_steps: List[transforms.Transform] = [
            transforms.Resize(self.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(self.resolution),
        ]
        if random_flip:
            transform_steps.append(transforms.RandomHorizontalFlip(p=0.5))
        transform_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        return transforms.Compose(transform_steps)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _read_caption(self, image_path: Path) -> str:
        caption_path = image_path.with_suffix(self.caption_extension)
        if caption_path.exists():
            text = caption_path.read_text(encoding="utf-8").strip()
            if text:
                return text
        if self.fallback_prompt:
            return self.fallback_prompt
        return image_path.parent.name.replace("_", " ").replace("-", " ")

    def __getitem__(self, index: int) -> dict:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            pixel_values = self.transform(image)
        caption = self._read_caption(image_path)
        tokenized = self.tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        return {
            "pixel_values": pixel_values,
            "input_ids": tokenized.input_ids[0],
        }


class LatentDataset(Dataset):
    def __init__(self, samples: List[Sample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        if sample.latents is None or sample.input_ids is None:
            raise ValueError("Cached sample is incomplete")
        return {"latents": sample.latents, "input_ids": sample.input_ids}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LoRA for Stable Diffusion with low VRAM usage.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--train_data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/lora"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="cosine")
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--caption_extension", type=str, default=".txt")
    parser.add_argument("--fallback_prompt", type=str, default="")
    parser.add_argument("--random_flip", action="store_true", default=True)
    parser.add_argument("--no_random_flip", dest="random_flip", action="store_false")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--cache_latents", action="store_true", default=True)
    parser.add_argument("--no_cache_latents", dest="cache_latents", action="store_false")
    parser.add_argument("--cache_latents_fp16", action="store_true", default=True)
    parser.add_argument("--no_cache_latents_fp16", dest="cache_latents_fp16", action="store_false")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--checkpointing_limit", type=int, default=3)
    parser.add_argument("--enable_xformers", action="store_true", default=False)
    parser.add_argument("--resume_from_checkpoint", type=Path, default=None)
    parser.add_argument("--save_safetensors", action="store_true", default=True)
    parser.add_argument("--no_save_safetensors", dest="save_safetensors", action="store_false")
    return parser.parse_args()


def find_image_files(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Training data directory not found: {data_dir}")
    image_paths = [path for path in sorted(data_dir.rglob("*")) if path.suffix.lower() in IMAGE_EXTENSIONS]
    if not image_paths:
        raise FileNotFoundError(f"No images found in {data_dir}")
    return image_paths


def collate_image_batch(examples: List[dict]) -> dict:
    if "pixel_values" in examples[0]:
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        input_ids = torch.stack([example["input_ids"] for example in examples])
        return {"pixel_values": pixel_values, "input_ids": input_ids}
    latents = torch.stack([example["latents"] for example in examples])
    input_ids = torch.stack([example["input_ids"] for example in examples])
    return {"latents": latents, "input_ids": input_ids}


def build_lora_attn_processors(unet: UNet2DConditionModel, rank: int) -> dict:
    attn_procs = {}
    block_out_channels = list(unet.config.block_out_channels)
    reversed_block_out_channels = list(reversed(block_out_channels))

    for name in unet.attn_processors.keys():
        if name.startswith("mid_block"):
            hidden_size = block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name.split(".")[1])
            hidden_size = reversed_block_out_channels[block_id]
        elif name.startswith("down_blocks"):
            block_id = int(name.split(".")[1])
            hidden_size = block_out_channels[block_id]
        else:
            continue

        cross_attention_dim = None if name.endswith("attn1.processor") else unet.config.cross_attention_dim

        # Build kwargs according to the LoRA processor constructor signature so
        # we remain compatible with multiple diffusers versions.
        try:
            import inspect

            sig = inspect.signature(LoRAAttnProcessor)
            param_names = list(sig.parameters.keys())
        except Exception:
            # Fallback: assume legacy signature
            param_names = []

        kwargs = {}

        # Hidden size param can have different names across versions.
        hidden_param_candidates = ["hidden_size", "hidden_dim", "in_channels", "hidden_channels"]
        for cand in hidden_param_candidates:
            if cand in param_names:
                kwargs[cand] = hidden_size
                break

        if "cross_attention_dim" in param_names:
            kwargs["cross_attention_dim"] = cross_attention_dim
        if "rank" in param_names:
            kwargs["rank"] = rank

        try:
            attn_procs[name] = LoRAAttnProcessor(**kwargs)
        except TypeError:
            # Last-resort: try positional args (hidden_size, cross_attention_dim, rank)
            try:
                attn_procs[name] = LoRAAttnProcessor(hidden_size, cross_attention_dim, rank)
            except Exception as exc:
                raise

    unet.set_attn_processor(attn_procs)
    return attn_procs


def save_lora_weights(output_dir: Path, unet: UNet2DConditionModel, use_safetensors: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if AttnProcsLayers is not None:
        state_dict = AttnProcsLayers(unet.attn_processors).state_dict()
    else:
        # Fallback: build a state dict from the attn_processors mapping.
        # Keys will be prefixed by the processor name to avoid collisions.
        state_dict = {}
        for proc_name, proc in unet.attn_processors.items():
            try:
                proc_state = proc.state_dict()
            except Exception:
                # If processor doesn't implement state_dict, skip it.
                continue
            for k, v in proc_state.items():
                state_dict[f"{proc_name}.{k}"] = v
    if use_safetensors:
        try:
            from safetensors.torch import save_file
        except ImportError:
            use_safetensors = False
        else:
            save_file(state_dict, str(output_dir / "pytorch_lora_weights.safetensors"))
            return
    torch.save(state_dict, output_dir / "pytorch_lora_weights.bin")


def save_checkpoint(output_dir: Path, unet: UNet2DConditionModel, step: int, use_safetensors: bool) -> None:
    checkpoint_dir = output_dir / f"checkpoint-{step}"
    save_lora_weights(checkpoint_dir, unet, use_safetensors=use_safetensors)

    checkpoints = sorted(
        [path for path in output_dir.glob("checkpoint-*") if path.is_dir()],
        key=lambda path: int(path.name.split("-")[1]),
    )
    while len(checkpoints) > 3:
        stale_checkpoint = checkpoints.pop(0)
        for child in stale_checkpoint.glob("*"):
            if child.is_file():
                child.unlink()
        stale_checkpoint.rmdir()


def cache_latents(
    accelerator: Accelerator,
    vae: AutoencoderKL,
    dataloader: DataLoader,
    weight_dtype: torch.dtype,
    use_fp16: bool,
) -> List[Sample]:
    cached_samples: List[Sample] = []
    # Ensure VAE is on the accelerator device with the intended dtype before encoding latents.
    try:
        vae.to(accelerator.device, dtype=weight_dtype)
    except Exception:
        # best-effort: if moving fails, continue and let downstream errors surface
        pass
    vae.eval()
    for batch in tqdm(dataloader, desc="Caching latents", disable=not accelerator.is_local_main_process):
        pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
        input_ids = batch["input_ids"].to("cpu")
        with torch.no_grad():
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
        if use_fp16:
            latents = latents.to(dtype=torch.float16)
        else:
            latents = latents.to(dtype=torch.float32)
        cached_samples.append(
            Sample(
                latents=latents.squeeze(0).cpu(),
                input_ids=input_ids.squeeze(0).cpu(),
            )
        )
    return cached_samples


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.joinpath("config").mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision=args.mixed_precision)
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    vae.enable_slicing()
    vae.enable_tiling()

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    if args.enable_xformers:
        try:
            unet.enable_xformers_memory_efficient_attention()
        except Exception as exc:  # pragma: no cover - optional optimization
            print(f"Warning: xFormers not enabled: {exc}")

    attn_procs = build_lora_attn_processors(unet, rank=args.rank)

    # Ensure LoRA processor parameters are trainable (some diffusers versions may
    # register processors but leave params non-trainable). We explicitly enable
    # grad for parameters inside the attn processors.
    for proc in attn_procs.values():
        for p in proc.parameters():
            p.requires_grad = True
    # Debugging: print attn processor and parameter stats to help diagnose why
    # no trainable parameters are detected in some environments.
    try:
        print("DEBUG: unet.attn_processors keys:", list(unet.attn_processors.keys()), flush=True)
        for name, proc in unet.attn_processors.items():
            try:
                state_keys = list(proc.state_dict().keys())
            except Exception:
                state_keys = []
            params = list(proc.parameters())
            total_elems = sum(p.numel() for p in params) if params else 0
            trainable_elems = sum(p.numel() for p in params if p.requires_grad) if params else 0
            print(
                f"DEBUG: proc {name}: type={type(proc).__name__}, params_count={len(params)}, total_elements={total_elems}, trainable_elements={trainable_elems}, state_keys={state_keys}",
                flush=True,
            )
        trainable_in_unet = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        print(f"DEBUG: trainable elements reported in unet.parameters(): {trainable_in_unet}", flush=True)
    except Exception as exc:
        print(f"DEBUG: failed to introspect attn processors: {exc}", flush=True)
    # Collect trainable parameters from UNet and any LoRA processors attached to it.
    trainable_params = [param for param in unet.parameters() if param.requires_grad]
    # Include params from attn processors if they are not part of unet.parameters()
    try:
        for proc in attn_procs.values():
            for p in proc.parameters():
                if p.requires_grad and p not in trainable_params:
                    trainable_params.append(p)
    except Exception:
        pass

    if not trainable_params:
        # Try PEFT-based injection fallback (newer diffusers versions prefer PEFT).
        try:
            from peft import LoraConfig, inject_adapter_in_model

            print("DEBUG: no trainable params found - injecting PEFT LoRA adapters (computing target module paths)", flush=True)
            # Dynamically discover exact nn.Linear submodule paths to target with PEFT.
            target_linear_names = []
            for name, module in unet.named_modules():
                # target attention projection matrices and output linear inside ModuleList
                if isinstance(module, torch.nn.Linear):
                    if name.endswith("to_q") or name.endswith("to_k") or name.endswith("to_v"):
                        target_linear_names.append(name)
                    # to_out may be a ModuleList; linear inside will have suffix like 'to_out.0'
                    if ".to_out." in name or name.endswith(".to_out.0") or name.endswith("to_out.0"):
                        target_linear_names.append(name)

            # If nothing matched, fall back to generic names (PEFT may try substring matching)
            if not target_linear_names:
                target_linear_names = ["to_q", "to_k", "to_v", "to_out.0"]

            # Deduplicate and limit
            target_linear_names = list(dict.fromkeys(target_linear_names))[:200]

            lora_cfg_kwargs = {"r": args.rank, "lora_alpha": args.rank, "target_modules": target_linear_names}
            try:
                lora_config = LoraConfig(**lora_cfg_kwargs)
            except TypeError:
                # Some PEFT versions have slightly different signatures
                lora_config = LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=target_linear_names)

            adapter_name = None
            try:
                inject_adapter_in_model(lora_config, unet, adapter_name=adapter_name)
            except TypeError:
                inject_adapter_in_model(lora_config, unet)

            # Recompute trainable params
            trainable_params = [param for param in unet.parameters() if param.requires_grad]
            if not trainable_params:
                raise RuntimeError(
                    "No trainable LoRA parameters were created - PEFT injection did not produce trainable params."
                )
        except ImportError:
            raise RuntimeError(
                "No trainable LoRA parameters were created and PEFT is not installed.\n"
                "Install PEFT (pip install peft) or use a diffusers version with trainable LoRA processors."
            )

    image_paths = find_image_files(args.train_data_dir)
    dataset = ImageCaptionDataset(
        image_paths=image_paths,
        tokenizer=tokenizer,
        resolution=args.resolution,
        caption_extension=args.caption_extension,
        fallback_prompt=args.fallback_prompt,
        random_flip=args.random_flip,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_image_batch,
        persistent_workers=args.dataloader_num_workers > 0,
    )

    if args.cache_latents:
        cached_samples = cache_latents(
            accelerator=accelerator,
            vae=vae,
            dataloader=DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=args.dataloader_num_workers,
                pin_memory=torch.cuda.is_available(),
                collate_fn=collate_image_batch,
                persistent_workers=args.dataloader_num_workers > 0,
            ),
            weight_dtype=weight_dtype,
            use_fp16=args.cache_latents_fp16,
        )
        dataset = LatentDataset(cached_samples)
        dataloader = DataLoader(
            dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_image_batch,
        )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)

    num_update_steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, dataloader, lr_scheduler)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.eval()
    vae.eval()
    unet.train()

    global_step = 0
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process, desc="Training")
    if args.resume_from_checkpoint is not None and args.resume_from_checkpoint.exists():
        print(f"Checkpoint resume requested, but automatic state restoration is not implemented. Starting from scratch: {args.resume_from_checkpoint}")

    for epoch in range(args.num_train_epochs):
        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(unet):
                if "latents" in batch:
                    latents = batch["latents"].to(accelerator.device, dtype=weight_dtype)
                else:
                    pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
                    with torch.no_grad():
                        latents = vae.encode(pixel_values).latent_dist.sample()
                        latents = latents * vae.config.scaling_factor

                input_ids = batch["input_ids"].to(accelerator.device)
                with torch.no_grad():
                    encoder_hidden_states = text_encoder(input_ids)[0]

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix(loss=f"{loss.item():.4f}")

                if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0 and accelerator.is_main_process:
                    save_checkpoint(args.output_dir, accelerator.unwrap_model(unet), global_step, use_safetensors=args.save_safetensors)

                if global_step >= args.max_train_steps:
                    break
        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora_weights(args.output_dir, accelerator.unwrap_model(unet), use_safetensors=args.save_safetensors)
        args.output_dir.joinpath("training_args.txt").write_text("\n".join(f"{key}={value}" for key, value in sorted(vars(args).items())), encoding="utf-8")
        print(f"LoRA saved to {args.output_dir}")


if __name__ == "__main__":
    main()
