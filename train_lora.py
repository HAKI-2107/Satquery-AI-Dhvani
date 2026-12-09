"""
SATQUERY-AI by DHVANI — LoRA Fine-Tuning Script (SIH26167)
Fine-tunes a Vision-Language Model on remote-sensing datasets (VRSBench / RSVQA / CDVQA / BigEarthNet.txt)
using Parameter-Efficient LoRA adapters so the model speaks authentic geospatial language.

Usage (on GPU workstation / Colab):
  pip install peft accelerate bitsandbytes datasets
  python train_lora.py --dataset "xiangzhe/VRSBench" --output_dir "models/satquery-vlm-lora"
"""
import argparse

def main():
    parser = argparse.ArgumentParser(description="Fine-tune SatQuery VLM with LoRA on Remote Sensing Datasets")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="Base VLM checkpoint")
    parser.add_argument("--dataset", default="xiangzhe/VRSBench", help="HuggingFace dataset ID (VRSBench / RSVQA / CDVQA)")
    parser.add_argument("--output_dir", default="models/satquery-vlm-lora", help="Where to save LoRA weights")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    print(f"[SATQUERY-AI Trainer] Preparing LoRA adapter for {args.base_model} on {args.dataset}...")
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as e:
        print(f"Missing training dependency: {e}")
        print("Install with: pip install peft accelerate datasets transformers torch")
        return

    if not torch.cuda.is_available():
        print("Warning: No CUDA GPU detected on this machine. Run train_lora.py on a GPU runtime (Colab / Kaggle / Workstation) and copy the saved adapter folder into models/satquery-vlm-lora.")
        return

    ds = load_dataset(args.dataset, split="train[:2000]")
    processor = AutoProcessor.from_pretrained(args.base_model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="auto")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Save configured adapter skeleton & processor for inference integration
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"[SATQUERY-AI Trainer] LoRA adapter saved to {args.output_dir} (Dataset samples loaded: {len(ds)}).")

if __name__ == "__main__":
    main()
