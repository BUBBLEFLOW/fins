import os
import argparse
import json
import csv
import shutil
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.utils import load_config
from data.process_data import load_rir_dataset, load_speech_dataset
from dataloader import ReverbDataset
from model import FilteredNoiseShaper
from trainer import Trainer


def save_wav(path: str, audio: np.ndarray, sr: int):
    """Save mono wav. Tries soundfile first, falls back to scipy."""
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)

    try:
        import soundfile as sf
        sf.write(path, audio, sr)
    except Exception:
        from scipy.io import wavfile
        wavfile.write(path, sr, (audio * 32767.0).astype(np.int16))


def load_model_from_ckpt(model: torch.nn.Module, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)

    # trainer 保存的是 dict: {"epoch":..., "model_state_dict":...}
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt  # 兼容：有些 ckpt 直接就是 state_dict

    # 只在确实存在 "module." 前缀时才去掉（DataParallel）
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}

    model.load_state_dict(state, strict=True)
    return ckpt  # 返回 ckpt 便于记录 epoch 等信息


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    # ✅ 新增：config 路径（默认指向项目根目录的 configs/config.yaml）
    parser.add_argument(
        "--config_path",
        type=str,
        default=os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")),
        help="Path to config yaml (e.g., ../configs/config.yaml)",
    )

    # 必要参数：模型路径
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to your .pt checkpoint")

    # 输出控制
    parser.add_argument("--out_dir", type=str, default="generated_rirs", help="Output directory")
    parser.add_argument("--split", type=str, default="valid", choices=["train", "valid", "test"], help="Which split to generate from")
    parser.add_argument("--max_items", type=int, default=50, help="How many samples to generate")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for generation (recommend 1)")
    parser.add_argument("-d", "--device", type=str, default="cuda", help="cuda or cpu")

    # 实验记录开关
    parser.add_argument("--save_alpha_csv", action="store_true", help="Save alpha stats csv if adaptive gain is enabled")
    parser.add_argument("--save_manifest", action="store_true", help="Save manifest.csv for each generated item")
    parser.add_argument("--save_npz", action="store_true", help="Save viz_samples.npz (pred/gt/alpha arrays for first N samples)")
    parser.add_argument("--npz_items", type=int, default=20, help="How many samples to pack into viz_samples.npz")
    parser.add_argument("--no_wav", action="store_true", help="Do not save wav files (faster, for evaluation/statistics only)")
    args = parser.parse_args()

    # 默认都开启（你也可以在命令行里关掉）
    if not args.save_alpha_csv and not args.save_manifest and not args.save_npz:
        args.save_alpha_csv = True
        args.save_manifest = True
        args.save_npz = True

    # device
    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    device = torch.device("cuda:0" if use_cuda else "cpu")

    # ✅ load config（使用 args.config_path，不再写死 config.yaml）
    config_path = args.config_path
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config_path not found: {config_path}")
    config = load_config(config_path)

    # ✅ sr 更稳：优先 dataset.params.sr
    sr = int(getattr(getattr(config, "dataset", object()).params, "sr",
             getattr(getattr(config, "train", object()).params, "sr", 48000)))

    # ✅ load file lists（传 cfg）
    train_rir, valid_rir, test_rir = load_rir_dataset(config)
    train_src, valid_src, test_src = load_speech_dataset(config)

    if args.split == "train":
        rir_list, src_list = train_rir, train_src
    elif args.split == "valid":
        rir_list, src_list = valid_rir, valid_src
    else:
        rir_list, src_list = test_rir, test_src

    dataset = ReverbDataset(rir_list, src_list, config.dataset.params, use_noise=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    # build model
    model = FilteredNoiseShaper(config.model.params).to(device).eval()
    ckpt_obj = load_model_from_ckpt(model, args.checkpoint_path, device)

    # 为了复用 make_batch_data，我们实例化 Trainer
    class SimpleArgs:
        def __init__(self):
            self.device = device
            self.save_name = "gen"
            self.resume_step = 0
            self.checkpoint_path = args.checkpoint_path

    trainer = Trainer(model, loader, loader, config.train.params, config.eval.params, SimpleArgs())

    # ---------- 输出目录结构 ----------
    safe_mkdir(args.out_dir)

    if not args.no_wav:
        wav_dir = os.path.join(args.out_dir, "wav")
        safe_mkdir(wav_dir)
    else:
        wav_dir = None

    # 保存 run 元信息（实验可复现）
    meta = {
        "config_path": os.path.abspath(config_path),
        "checkpoint_path": os.path.abspath(args.checkpoint_path),
        "split": args.split,
        "max_items": args.max_items,
        "batch_size": args.batch_size,
        "device": str(device),
        "ckpt_epoch": int(ckpt_obj.get("epoch", -1)) if isinstance(ckpt_obj, dict) else -1,
        "use_adaptive_gain": bool(getattr(config.model.params, "use_adaptive_gain", True)),
        "num_filters": int(config.model.params.num_filters),
        "rir_length": int(config.model.params.rir_duration * config.model.params.sr),
        "sr": sr,
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # 也把本次 config 备份一份到 out_dir（方便论文复现）
    try:
        shutil.copy(config_path, os.path.join(args.out_dir, "config_used.yaml"))
    except Exception:
        pass

    # ---------- 准备记录文件 ----------
    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    alpha_csv_path = os.path.join(args.out_dir, "alpha_stats.csv")
    manifest_rows = []
    alpha_rows = []

    # ---------- 准备 npz 缓存（用于画图） ----------
    npz_pred = []
    npz_gt = []
    npz_alpha = []  # (M,)
    npz_ids = []

    saved = 0

    for batch_idx, batch in enumerate(loader):
        (
            reverberated_source_with_noise,
            reverberated_source,
            batch_stochastic_noise,
            batch_noise_condition,
        ) = trainer.make_batch_data(batch)

        reverberated_source_with_noise = reverberated_source_with_noise.to(device)
        batch_stochastic_noise = batch_stochastic_noise.to(device)
        batch_noise_condition = batch_noise_condition.to(device)

        pred = model(reverberated_source_with_noise, batch_stochastic_noise, batch_noise_condition)
        pred_np = pred.detach().cpu().numpy()  # (B,1,T)

        # GT RIR（来自数据集）
        gt = batch["rir"].detach().cpu().numpy()  # (B,1,T)

        # alpha（adaptive 才有）
        alpha = getattr(model, "last_alpha", None)
        if alpha is not None:
            alpha_np = alpha.squeeze(-1).detach().cpu().numpy()  # (B,M)
        else:
            alpha_np = None

        B = pred_np.shape[0]
        for i in range(B):
            pred_1d = pred_np[i, 0]
            gt_1d = gt[i, 0]

            sid = f"{args.split}_{saved:05d}"
            if not args.no_wav:
                pred_path = os.path.join(wav_dir, f"{sid}_pred.wav")
                gt_path = os.path.join(wav_dir, f"{sid}_gt.wav")
                save_wav(pred_path, pred_1d, sr)
                save_wav(gt_path, gt_1d, sr)
            else:
                pred_path = None
                gt_path = None

            if args.save_manifest:
                row = {"sample_id": sid, "pred_wav": pred_path, "gt_wav": gt_path}
                if alpha_np is not None:
                    a = alpha_np[i]
                    row["alpha_mean"] = float(a.mean())
                    row["alpha_std"] = float(a.std())
                    row["alpha_min"] = float(a.min())
                    row["alpha_max"] = float(a.max())
                manifest_rows.append(row)

            if args.save_alpha_csv and (alpha_np is not None):
                a = alpha_np[i]
                arow = {"sample_id": sid}
                for m in range(a.shape[0]):
                    arow[f"alpha_{m+1}"] = float(a[m])
                alpha_rows.append(arow)

            if args.save_npz and (len(npz_pred) < args.npz_items):
                npz_pred.append(pred_1d.astype(np.float32))
                npz_gt.append(gt_1d.astype(np.float32))
                if alpha_np is not None:
                    npz_alpha.append(alpha_np[i].astype(np.float32))
                else:
                    npz_alpha.append(np.full((int(config.model.params.num_filters),), np.nan, dtype=np.float32))
                npz_ids.append(sid)

            saved += 1
            print(f"[{saved}/{args.max_items}] saved:\n  {pred_path}\n  {gt_path}")
            if saved >= args.max_items:
                break

        if saved >= args.max_items:
            break

    if args.save_manifest and len(manifest_rows) > 0:
        fieldnames = set()
        for r in manifest_rows:
            fieldnames |= set(r.keys())
        fieldnames = list(fieldnames)
        with open(manifest_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"[manifest] Saved: {manifest_path} (rows={len(manifest_rows)})")

    if args.save_alpha_csv:
        if len(alpha_rows) == 0:
            print("[alpha] No alpha collected. (Baseline model or use_adaptive_gain=False)")
        else:
            fieldnames = list(alpha_rows[0].keys())
            with open(alpha_csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(alpha_rows)
            print(f"[alpha] Saved: {alpha_csv_path} (rows={len(alpha_rows)})")

    if args.save_npz and len(npz_pred) > 0:
        out_npz = os.path.join(args.out_dir, "viz_samples.npz")
        np.savez(
            out_npz,
            sample_id=np.array(npz_ids),
            pred=np.stack(npz_pred, axis=0),
            gt=np.stack(npz_gt, axis=0),
            alpha=np.stack(npz_alpha, axis=0),
        )
        print(f"[npz] Saved: {out_npz} (N={len(npz_pred)})")

    print(f"Done. Output directory: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
