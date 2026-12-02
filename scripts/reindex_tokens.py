"""
reindex_tokens.py —— 把现有 Chroma 块按 token 重新切分（P1-5 迁移工具）

用途：现有块是 500 字符切块，Embedding 模型默认只吃 128/256 token，尾部可能被截断。
本脚本读取已入库的每个块正文，按 tokenizer 切成 <= max_tokens 的小块，保留
source/doc_id/权限标签，然后替换旧块。不会读取 docs/ 原件，因此上传的文档也会保留。

默认 dry-run，只打印将产生多少块；确认后加 --apply：
    python scripts/reindex_tokens.py --apply --max-tokens 200 --overlap 24

注意：会重新 embedding，耗时与块数成正比；执行前建议备份 chroma_data/。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import collection, get_embed_model  # noqa: E402


def build_chunks(text, tokenizer, max_tokens, overlap):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    step = max(1, max_tokens - overlap)
    chunks = []
    for start in range(0, len(ids), step):
        part = ids[start:start + max_tokens]
        if not part:
            break
        decoded = tokenizer.decode(part, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False).strip()
        if decoded:
            chunks.append(decoded)
        if start + max_tokens >= len(ids):
            break
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=24)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    data = collection.get(include=["documents", "metadatas"])
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    old_ids = data.get("ids") or []
    if not old_ids:
        print("知识库为空，无需迁移")
        return

    tokenizer = get_embed_model().tokenizer
    new_ids, new_docs, new_metas = [], [], []
    for old_id, text, meta in zip(old_ids, docs, metas):
        meta = dict(meta or {})
        pieces = build_chunks(text or "", tokenizer, args.max_tokens, args.overlap)
        for i, piece in enumerate(pieces):
            new_ids.append(f"{old_id}__t{i}")
            new_docs.append(piece)
            m = dict(meta)
            m["chunk_index"] = int(meta.get("chunk_index", 0)) * 1000 + i
            new_metas.append(m)

    print(f"旧块 {len(old_ids)} -> 新块 {len(new_ids)}（max_tokens={args.max_tokens}, overlap={args.overlap}）")
    if not args.apply:
        print("dry-run：未写入；确认后加 --apply")
        return

    for i in range(0, len(new_ids), 64):
        collection.add(
            ids=new_ids[i:i + 64],
            documents=new_docs[i:i + 64],
            metadatas=new_metas[i:i + 64],
        )
        print(f"  写入 {min(i + 64, len(new_ids))}/{len(new_ids)}")
    collection.delete(ids=old_ids)
    print(f"完成：删除旧块 {len(old_ids)}，新增 {len(new_ids)}，当前总数 {collection.count()}")


if __name__ == "__main__":
    main()
