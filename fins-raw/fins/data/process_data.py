import random
from pathlib import Path

random.seed(0)

def split_list(items, train_ratio, valid_ratio):
    """
    简单按列表顺序切分（前提：调用前已 shuffle）
    """
    assert train_ratio + valid_ratio < 1
    n_train = int(len(items) * train_ratio)
    n_valid = int(len(items) * valid_ratio)
    train_items = items[:n_train]
    valid_items = items[n_train : n_train + n_valid]
    test_items  = items[n_train + n_valid :]
    return train_items, valid_items, test_items

# =========================================================
# 1) 你的 RIR 数据集：按房间切分（room-disjoint）
# =========================================================
def load_my_rir_room_disjoint(
    rir_root: str,
    train_room_ratio: float = 0.8,
    valid_room_ratio: float = 0.1,
    limit_per_room: int | None = None,
):
    """
    读取你的 1s RIR（wav），目录结构形如：
      rir_root/
        300/
          300_1_img.wav
          300_2_img.wav
        301/
        ...

    - 按“房间文件夹”划分 train/valid/test（房间不重叠）
    - 每个 split 内再把文件展开成 Path 列表返回
    """
    rir_root = Path(rir_root)
    assert rir_root.exists(), f"rir_root not found: {rir_root}"

    # 1) 找到所有房间目录：名字必须是数字（300,301,...）
    room_dirs = [p for p in rir_root.iterdir() if p.is_dir() and p.name.isdigit()]
    if not room_dirs:
        raise RuntimeError(f"No room folders (digit names) found under: {rir_root}")

    # 2) 房间级 shuffle & split
    room_dirs = sorted(room_dirs, key=lambda p: int(p.name))
    random.shuffle(room_dirs)

    train_rooms, valid_rooms, test_rooms = split_list(
        room_dirs, train_room_ratio, valid_room_ratio
    )

    def gather(room_list):
        files = []
        for rd in room_list:
            wavs = sorted(rd.glob("*.wav"))
            # 可选：每个房间限制数量（你一般每房15条，不限也行）
            if limit_per_room is not None:
                wavs = wavs[:limit_per_room]
            files.extend(wavs)
        random.shuffle(files)
        return files

    train_files = gather(train_rooms)
    valid_files = gather(valid_rooms)
    test_files  = gather(test_rooms)

    # 打印一下房间统计，防止误切
    print(f"[RIR] rooms: total={len(room_dirs)}, train={len(train_rooms)}, valid={len(valid_rooms)}, test={len(test_rooms)}")
    print(f"[RIR] files: train={len(train_files)}, valid={len(valid_files)}, test={len(test_files)}")
    return train_files, valid_files, test_files

# =========================================================
# 2) DAPS：保持你原来逻辑不变
# =========================================================
def load_speech_dataset_daps(
    daps_root: str,
    train_ratio: float = 0.7,
    valid_ratio: float = 0.1,
    limit: int = 500,
):
    speech_files = list(Path(daps_root).rglob("*.wav"))
    # 过滤 macOS 资源叉/隐藏文件
    speech_files = [p for p in speech_files if not p.name.startswith("._")]

    random.shuffle(speech_files)
    speech_files = speech_files[:limit]

    train_files, valid_files, test_files = split_list(speech_files, train_ratio, valid_ratio)
    print(f"[DAPS] files: train={len(train_files)}, valid={len(valid_files)}, test={len(test_files)}")
    return train_files, valid_files, test_files


# =========================================================
# 3) 你训练时用的统一入口（给 Trainer / dataloader 调）
# =========================================================
def load_rir_dataset(cfg):
    """
    让外部像原来一样调用 load_rir_dataset(cfg)
    你只需要在 config.yaml 里加一个 my_rir_root 或写死路径
    """
    # 推荐：写到 cfg.dataset 里，比如 cfg.dataset.my_rir_root
    rir_root = getattr(cfg.dataset, "my_rir_root", None)
    if rir_root is None:
        raise ValueError("Please set cfg.dataset.my_rir_root to your 1s RIR folder")

    return load_my_rir_room_disjoint(
        rir_root=rir_root,
        train_room_ratio=0.8,
        valid_room_ratio=0.1,
        limit_per_room=None,
    )

def load_speech_dataset(cfg):
    return load_speech_dataset_daps(
        daps_root=cfg.dataset.daps_root,
        train_ratio=0.7,
        valid_ratio=0.1,
        limit=500,
    )


if __name__ == "__main__":
    # 这里用于你本地自测
    class Dummy: pass
    cfg = Dummy()
    cfg.dataset = Dummy()
    cfg.dataset.my_rir_root = r"/autodl-fs/fins/fins dataset/1s_wav"  # 改成你的
    cfg.dataset.daps_root   = r"/autodl-fs/data/fins/fins dataset/DAPS"  # autodl 上用这个

    tr, va, te = load_rir_dataset(cfg)
    ts, vs, es = load_speech_dataset(cfg)
