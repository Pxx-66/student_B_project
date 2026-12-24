# -*- coding: utf-8 -*-
"""
数据加载模块
============

把各数据集的原始文件统一成「扁平交互表」，供 MIRT 模型训练。

支持两种原始格式：

1. ASSISTments 三行格式（assist2009/、assist2015/ 下的 train.csv、test.csv）
   每 3 行描述一个学生：
       第 1 行：答题数 n
       第 2 行：n 个知识点 ID，逗号分隔
       第 3 行：n 个对错标记（1=答对，0=答错），逗号分隔

2. XES3G5M raw csv（xes3g5m/ 下的 xes3g5m_train_raw.csv、xes3g5m_test_raw.csv）
   每行一个学生的序列，字段：
       fold, uid, questions, concepts, responses, timestamps, selectmasks, is_repeat
   其中列表字段用空格分隔。

统一输出（DatasetBundle）：
   students   每个交互对应的学生编号（0 起，train 学生在前、test 学生接在后面）
   items      每个交互对应的题目编号
   skills     每个交互对应的知识点编号（0..K-1，重映射后）
   responses  对错（1.0 / 0.0）
   split      0=训练学生，1=测试学生
   item_skill 每个题目对应的主知识点编号，长度 = n_items
   skill_names 知识点名称列表，按原始 skill_id 升序排列
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #

@dataclass
class DatasetBundle:
    """一个数据集的全部训练所需信息。"""
    name: str
    students: np.ndarray      # (N,) int32
    items: np.ndarray         # (N,) int32
    skills: np.ndarray        # (N,) int32
    responses: np.ndarray     # (N,) float32
    split: np.ndarray         # (N,) int8, 0=train 1=test
    item_skill: np.ndarray    # (n_items,) int32，每题的主知识点
    Q: np.ndarray             # (n_items, n_skills) float32，题目-知识点关联矩阵
    skill_names: List[str]    # 长度 K
    n_students: int
    n_items: int
    n_skills: int
    n_train_students: int
    n_test_students: int

    def summary(self) -> str:
        tr = int((self.split == 0).sum())
        te = int((self.split == 1).sum())
        density = self.Q.sum() / (self.Q.shape[0] * self.Q.shape[1])
        return (
            f"{self.name}: 学生 {self.n_students} "
            f"(train {self.n_train_students} / test {self.n_test_students}) | "
            f"题目 {self.n_items} | 知识点 {self.n_skills} | "
            f"交互 {len(self.students)} (train {tr} / test {te}) | "
            f"Q矩阵稀疏度 {1 - density:.3f}"
        )


# --------------------------------------------------------------------------- #
# 原始文件读取
# --------------------------------------------------------------------------- #

def read_three_line_csv(path: Path) -> List[Tuple[List[int], List[int]]]:
    """读 ASSISTments 三行格式，返回 [(skill_ids, responses), ...]。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到文件：{path}")

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    seqs: List[Tuple[List[int], List[int]]] = []
    i = 0
    while i + 2 < len(lines):
        head = lines[i].strip()
        if not head:
            i += 1
            continue
        try:
            n = int(head)
        except ValueError:
            i += 1
            continue

        skills = [int(x) for x in lines[i + 1].split(",") if x.strip()]
        resps = [int(x) for x in lines[i + 2].split(",") if x.strip()]
        m = min(n, len(skills), len(resps))
        if m > 0:
            seqs.append((skills[:m], resps[:m]))
        i += 3
    return seqs


def read_skill_mapping(path: Path) -> Dict[int, str]:
    """读 skill_mapping.txt（tab 分隔：ID -> 名称），返回 {skill_id: name}。"""
    mapping: Dict[int, str] = {}
    if not path.exists():
        return mapping
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        try:
            sid = int(parts[0].strip())
        except ValueError:
            continue
        # 部分名称在原始文件里自带引号（如 "Order of Operations +,-,/,* ..."），
        # 这里剥掉首尾引号，避免写出 CSV 时被二次转义
        name = parts[1].strip().strip('"').strip("'").strip()
        mapping[sid] = name
    return mapping


def _parse_int_list(text: str) -> List[int]:
    """
    把列表字段解析成 int 列表。

    兼容两种写法：
      - 空格分隔：'3751 3752 3753'
      - 逗号分隔：'3751,3752,3753'
    """
    if not text:
        return []
    text = text.replace(",", " ").strip()
    if not text:
        return []
    return [int(x) for x in text.split()]


def read_xes_raw_csv(path: Path) -> List[Tuple[List[int], List[int], List[int], List[int]]]:
    """
    读 XES3G5M raw csv，返回 [(questions, concepts, responses, selectmasks), ...]。

    selectmasks 为 1 表示该位置有效，-1 表示填充位（需要丢弃）。
    """
    if not path.exists():
        raise FileNotFoundError(f"找不到文件：{path}")

    out = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qs = _parse_int_list(row.get("questions", ""))
            cs = _parse_int_list(row.get("concepts", ""))
            rs = _parse_int_list(row.get("responses", ""))
            ms = _parse_int_list(row.get("selectmasks", ""))
            out.append((qs, cs, rs, ms))
    return out


# --------------------------------------------------------------------------- #
# 构建统一数据
# --------------------------------------------------------------------------- #

def _assist_bundle(name: str, dirpath: Path) -> DatasetBundle:
    """构建 ASSISTments 类数据集（一道题只考一个知识点，item 就是 skill）。"""
    train_seqs = read_three_line_csv(dirpath / "train.csv")
    test_seqs = read_three_line_csv(dirpath / "test.csv")
    mapping = read_skill_mapping(dirpath / "skill_mapping.txt")

    # 知识点 ID 重映射：按原始 ID 升序，保证列顺序稳定
    all_skill_ids = sorted({s for seq, _ in train_seqs + test_seqs for s in seq})
    id2idx = {sid: i for i, sid in enumerate(all_skill_ids)}
    n_skills = len(all_skill_ids)

    # 这个数据集里 item 与 skill 一一对应
    item_skill = np.arange(n_skills, dtype=np.int32)
    n_items = n_skills

    # 知识点名称：优先用 skill_mapping，缺的用 ID 兜底
    #
    # 注意：ASSISTments 2015 的 skill_mapping.txt 存的是「原始ID -> 紧凑编号」，
    # 并不是名称表。这里先判断里面的值是不是几乎全是纯数字，若是则弃用，
    # 统一用 "Skill {id}" 命名，避免出现 "1:7" 这种看不懂的列名。
    usable_names = False
    if mapping:
        numeric = sum(1 for v in mapping.values() if v.strip().lstrip("-").isdigit())
        usable_names = numeric <= len(mapping) * 0.5

    if usable_names:
        skill_names = [mapping.get(sid, f"Skill {sid}") for sid in all_skill_ids]
    else:
        skill_names = [f"Skill {sid}" for sid in all_skill_ids]

    students, items, skills, responses, split = [], [], [], [], []
    n_train = len(train_seqs)

    for sid_stu, seqs in enumerate((train_seqs, test_seqs)):
        for local_i, (sk_list, rp_list) in enumerate(seqs):
            stu_id = local_i if sid_stu == 0 else n_train + local_i
            for s, r in zip(sk_list, rp_list):
                k = id2idx[s]
                students.append(stu_id)
                items.append(k)
                skills.append(k)
                responses.append(float(r))
                split.append(sid_stu)

    return DatasetBundle(
        name=name,
        students=np.asarray(students, dtype=np.int32),
        items=np.asarray(items, dtype=np.int32),
        skills=np.asarray(skills, dtype=np.int32),
        responses=np.asarray(responses, dtype=np.float32),
        split=np.asarray(split, dtype=np.int8),
        item_skill=item_skill,
        Q=np.eye(n_skills, dtype=np.float32),
        skill_names=skill_names,
        n_students=n_train + len(test_seqs),
        n_items=n_items,
        n_skills=n_skills,
        n_train_students=n_train,
        n_test_students=len(test_seqs),
    )


def _xes_bundle(name: str, dirpath: Path) -> DatasetBundle:
    """
    构建 XES3G5M 数据集。

    与 MIRT 版本不同，这里保留每道题的**全部关联知识点**，
    用于构建真正的 Q 矩阵（题目 × 知识点），这是 NeuralCD 的核心输入。
    """
    train_rows = read_xes_raw_csv(dirpath / "xes3g5m_train_raw.csv")
    test_rows = read_xes_raw_csv(dirpath / "xes3g5m_test_raw.csv")

    # 统计题目、知识点，同时记录每道题关联的所有知识点
    q_ids = set()
    k_ids = set()
    item_concepts: Dict[int, set] = {}

    for rows in (train_rows, test_rows):
        for qs, cs, _, ms in rows:
            for q, c, m in zip(qs, cs, ms):
                if m != 1:
                    continue
                q_ids.add(q)
                k_ids.add(c)
                item_concepts.setdefault(q, set()).add(c)

    # 可选：如果目录里放了知识点名称表，就用真实名称
    mapping: Dict[int, str] = {}
    for cand in ("kc_mapping.txt", "skill_mapping.txt", "kc_names.txt"):
        p = dirpath / cand
        if p.exists():
            mapping = read_skill_mapping(p)
            break

    sorted_k = sorted(k_ids)
    k2idx = {k: i for i, k in enumerate(sorted_k)}
    sorted_q = sorted(q_ids)
    q2idx = {q: i for i, q in enumerate(sorted_q)}

    n_skills = len(sorted_k)
    n_items = len(sorted_q)
    skill_names = [mapping.get(k, f"KC{k}") for k in sorted_k]

    # Q 矩阵：Q[i, k] = 1 表示题目 i 考察知识点 k
    Q = np.zeros((n_items, n_skills), dtype=np.float32)
    for q, ks in item_concepts.items():
        qi = q2idx[q]
        for k in ks:
            Q[qi, k2idx[k]] = 1.0

    # 主知识点 = Q 中第一个为 1 的维度，供需要单技能的场合使用
    item_skill = Q.argmax(axis=1).astype(np.int32)

    students, items, skills, responses, split = [], [], [], [], []
    n_train = len(train_rows)

    for sid_stu, rows in enumerate((train_rows, test_rows)):
        for local_i, (qs, cs, rs, ms) in enumerate(rows):
            stu_id = local_i if sid_stu == 0 else n_train + local_i
            for q, c, r, m in zip(qs, cs, rs, ms):
                if m != 1:
                    continue
                students.append(stu_id)
                items.append(q2idx[q])
                skills.append(k2idx[c])
                responses.append(float(r))
                split.append(sid_stu)

    return DatasetBundle(
        name=name,
        students=np.asarray(students, dtype=np.int32),
        items=np.asarray(items, dtype=np.int32),
        skills=np.asarray(skills, dtype=np.int32),
        responses=np.asarray(responses, dtype=np.float32),
        split=np.asarray(split, dtype=np.int8),
        item_skill=item_skill,
        Q=Q,
        skill_names=skill_names,
        n_students=n_train + len(test_rows),
        n_items=n_items,
        n_skills=n_skills,
        n_train_students=n_train,
        n_test_students=len(test_rows),
    )


# 数据集名 -> 目录名
DATASET_DIRS = {
    "assist2009": "assist2009",
    "assist2015": "assist2015",
    "xes3g5m": "xes3g5m",
}


def load_dataset(root: Path, name: str) -> DatasetBundle:
    """按数据集名加载，root 是包含各数据集文件夹的根目录。"""
    if name not in DATASET_DIRS:
        raise ValueError(f"未知数据集 {name}，可选：{list(DATASET_DIRS)}")
    dirpath = root / DATASET_DIRS[name]
    if not dirpath.exists():
        raise FileNotFoundError(f"找不到数据集目录：{dirpath}")
    if name == "xes3g5m":
        return _xes_bundle(name, dirpath)
    return _assist_bundle(name, dirpath)


def find_data_root(start: Optional[Path] = None, max_up: int = 4) -> Path:
    """
    自动定位数据根目录。

    判定标准：该目录下同时存在 assist2009/ 和 assist2015/ 两个子目录。
    从 start（默认脚本所在目录）开始，逐层向上查找，最多上溯 max_up 层。

    这样无论代码被放在：
        - 数据根目录里（与 assist2009/ 同级）
        - 数据根目录的子文件夹里（如 mirt_cd/）
        - 甚至再深一层
    都能自动找到数据，不需要手动指定路径。
    """
    cur = (start or Path(__file__).resolve().parent).resolve()
    for _ in range(max_up + 1):
        if (cur / "assist2009").is_dir() and (cur / "assist2015").is_dir():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent

    raise FileNotFoundError(
        "未能自动定位数据目录。请确认下列结构存在：\n"
        "  任意目录/\n"
        "  ├── assist2009/   (train.csv, test.csv, skill_mapping.txt)\n"
        "  ├── assist2015/\n"
        "  ├── xes3g5m/      (xes3g5m_train_raw.csv, xes3g5m_test_raw.csv)\n"
        "  └── 本代码目录/\n"
        "也可以用 --root 手动指定数据根目录。"
    )


# --------------------------------------------------------------------------- #
# 批次迭代
# --------------------------------------------------------------------------- #

def make_batches(n: int, batch_size: int, shuffle: bool, rng: np.random.Generator):
    """生成索引批次。"""
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    try:
        root = find_data_root()
    except FileNotFoundError as exc:
        print(exc)
        raise SystemExit(1)

    print(f"数据根目录：{root}\n")
    for name in DATASET_DIRS:
        try:
            bundle = load_dataset(root, name)
            print(bundle.summary())
        except FileNotFoundError as exc:
            print(f"[跳过] {exc}")
