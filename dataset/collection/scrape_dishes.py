"""按菜品清单从百度图片抓取图片，并做「对题」校验 + 基础清洗。

为什么要换源：Bing 的 async 接口在本机环境被降级，单次查询只返回 1 条无关结果，
抓回来的图里混大量风景/人物/示意图。百度 acjson 接口稳定返回 30 条/页，且带标题。

三道过滤（精准优先）：
  1. 标题校验 —— 标题必须提到菜名（完整菜名，或"前两字 + 后两字"同时出现），
     直接挡掉跑题的图（菜谱页里的配角图、无关内容）
  2. 尺寸校验 —— 短边 >= 360、长宽比 0.6~1.8（排除拼图、长图、菜谱长截图）
  3. dHash 去重

用法：
  python scrape_dishes.py --per-class 250 --workers 8
  python scrape_dishes.py --only 红烧肉,宫保鸡丁
  python scrape_dishes.py --per-class 250 --clean      # 先清空已有图再抓
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image
import io

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
ROOT = Path(r"d:\trae\food-calorie-ai")
PLAN = ROOT / "data" / "dishes_plan.json"
OUT = ROOT / "data" / "real_dishes"
IMG_EXT = (".jpg", ".png", ".webp")

# 部分菜名在网络上更常用的叫法，用于补足样本（搜索词 + 标题校验都认）
ALIAS = {
    "韭菜炒蛋": ["韭菜炒鸡蛋"],
    "番茄蛋汤": ["西红柿鸡蛋汤", "番茄鸡蛋汤"],
    "清炒时蔬": ["清炒青菜", "清炒蔬菜", "清炒菜心", "炒青菜"],
    "冬瓜排骨汤": ["冬瓜汤", "排骨冬瓜汤"],
    "土豆丝": ["酸辣土豆丝", "炒土豆丝"],
    "米饭": ["白米饭", "一碗米饭"],
    "炒面": ["炒面条", "家常炒面"],
}


# 弱类的专属搜索词：这些类用通用词抓到的图太杂或太少，换成更具体的说法
WEAK_QUERIES = {
    "可乐":   ["可乐 易拉罐", "可乐 玻璃杯", "可口可乐 瓶装", "冰可乐 一杯"],
    "米饭":   ["白米饭 一碗", "白米饭 特写", "米饭 碗装", "白饭 中式"],
    "麻辣烫": ["麻辣烫 一碗", "麻辣烫 菜品 实拍", "麻辣烫 自选", "麻辣烫 冒菜"],
    "小笼包": ["小笼包 一笼", "小笼包 特写", "小笼包 蒸笼", "小笼包 上海"],
    "炸串":   ["炸串 一串", "炸串 实拍", "街边炸串", "炸串 盘子"],
    "面条":   ["面条 一碗", "清汤面 一碗", "面条 碗装", "汤面 实拍"],
    "烧烤":   ["烧烤 肉串", "烤串 实拍", "烧烤 摆盘", "烧烤 羊肉串"],
    "关东煮": ["关东煮 一串", "关东煮 便利店", "关东煮 实物", "关东煮 汤"],
    "小炒肉": ["小炒肉 农家", "辣椒炒肉 一盘", "小炒肉 特写", "农家小炒肉"],
    "香蕉":   ["香蕉 一串", "香蕉 特写", "香蕉 摆盘", "香蕉 果盘"],
    "馄饨":   ["馄饨 一碗", "馄饨 汤", "小馄饨 实拍", "鲜肉馄饨"],
    "咖啡":   ["咖啡 一杯", "拿铁 一杯", "美式咖啡 杯子", "咖啡 拉花"],
    "包子":   ["包子 一笼", "肉包 特写", "包子 早餐", "白面包子"],
    "葡萄":   ["葡萄 一串", "紫葡萄 特写", "葡萄 果盘", "青提 葡萄"],
    "西瓜":   ["西瓜 切块", "西瓜 一片", "西瓜 果盘", "西瓜 冰镇"],
    "苹果":   ["苹果 一个", "红苹果 特写", "苹果 果盘", "富士苹果"],
    "白粥":   ["白粥 一碗", "大米粥 特写", "白粥 早餐", "稀饭 一碗"],
    "奶茶":   ["奶茶 一杯", "珍珠奶茶 特写", "奶茶 外卖杯", "奶茶 杯装"],
    "酸菜鱼": ["酸菜鱼 一盆", "酸菜鱼 特写", "酸菜鱼 餐馆", "老坛酸菜鱼"],
    "水煮鱼": ["水煮鱼 一盆", "水煮鱼 特写", "水煮鱼 红油", "川味水煮鱼"],
    "地三鲜": ["地三鲜 一盘", "地三鲜 特写", "东北地三鲜", "地三鲜 家常"],
}


def load_plan():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    dishes = []
    for group, items in plan.items():
        if group.startswith("_"):
            continue
        for it in items:
            dishes.append({"zh": it["zh"], "kcal": it["kcal"], "group": group})
    return dishes


def http_get(url, timeout=15, accept=None):
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Referer": "https://image.baidu.com/",
        "Accept": accept or "image/avif,image/webp,image/*,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------- 搜索
def search_baidu(query, pages=6):
    """返回 [{url, title}]，url 取百度图床的 middleURL（约 500px，够 224 训练）。"""
    out = []
    for p in range(pages):
        url = ("https://image.baidu.com/search/acjson?tn=resultjson_com&logid=1"
               "&ipn=rj&ct=201326592&is=&fp=result&"
               f"word={urllib.parse.quote(query)}&pn={p * 30}&rn=30&gsm=1e")
        try:
            raw = http_get(url, accept="application/json, text/plain, */*")
            d = json.loads(raw.decode("utf-8", "ignore"))
        except Exception as e:
            print(f"    [warn] 搜索失败 {query} p{p}: {type(e).__name__}", flush=True)
            time.sleep(1.0)
            continue
        n = 0
        for x in d.get("data") or []:
            u = x.get("middleURL") or x.get("hoverURL") or x.get("thumbURL")
            if not u:
                continue
            out.append({"url": u,
                        "title": x.get("fromPageTitleEnc") or "",
                        "w": x.get("width") or 0,
                        "h": x.get("height") or 0})
            n += 1
        time.sleep(0.5)
    return out


def title_match(title, name):
    """标题是否真的在讲这道菜：完整菜名出现，或"前两字 + 后两字"同时出现。"""
    if not title:
        return False
    t = title.replace(" ", "")
    if name in t:
        return True
    if len(name) >= 3 and name[:2] in t and name[-2:] in t:
        return True
    return False


# ---------------------------------------------------------------- 图片校验
def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def check_image(data, min_side=360, ar_lo=0.6, ar_hi=1.8):
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        w, h = img.size
        if min(w, h) < min_side:
            return None
        ar = w / h
        if ar < ar_lo or ar > ar_hi:
            return None
        fmt = (img.format or "JPEG").lower()
        ext = ".png" if fmt == "png" else (".webp" if fmt == "webp" else ".jpg")
        return dhash(img.convert("RGB")), data, ext
    except Exception:
        return None


def fetch_one(item, name, min_side):
    try:
        data = http_get(item["url"])
    except Exception:
        return None
    return check_image(data, min_side=min_side)


# ---------------------------------------------------------------- 单类抓取
def scrape_one(dish, target, pages, workers, min_side):
    name = dish["zh"]
    cdir = OUT / name
    cdir.mkdir(parents=True, exist_ok=True)
    have = len([p for p in cdir.rglob("*") if p.suffix.lower() in IMG_EXT])
    if have >= target:
        print(f"[跳过] {name} 已有 {have} 张", flush=True)
        return have

    names = [name] + ALIAS.get(name, [])
    queries = list(WEAK_QUERIES.get(name, []))
    for k in names:
        queries += [k, f"{k} 菜品", f"{k} 美食", f"{k} 实拍", f"{k} 图片"]
    cands, seen = [], set()
    for q in queries:
        for it in search_baidu(q, pages=pages):
            if it["url"] in seen:
                continue
            seen.add(it["url"])
            if any(title_match(it["title"], k) for k in names):
                cands.append(it)

    existing = set()
    for p in cdir.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            try:
                with Image.open(p) as im:
                    existing.add(dhash(im.convert("RGB")))
            except Exception:
                pass

    saved, idx = have, have
    ex = ThreadPoolExecutor(max_workers=workers)
    futs = [ex.submit(fetch_one, it, name, min_side) for it in cands]
    try:
        for fut in as_completed(futs):
            if saved >= target:
                break
            v = fut.result()
            if v is None:
                continue
            h, data, ext = v
            if h in existing:
                continue
            existing.add(h)
            (cdir / f"{idx:05d}{ext}").write_bytes(data)
            idx += 1
            saved += 1
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    print(f"[完成] {name}: {saved}/{target}（候选 {len(seen)}，标题对题 {len(cands)}）", flush=True)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--pages", type=int, default=4, help="每个关键词翻几页（每页 30 条）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-side", type=int, default=360)
    ap.add_argument("--only", default="")
    ap.add_argument("--clean", action="store_true", help="先删掉该类已有图片")
    args = ap.parse_args()

    dishes = load_plan()
    if args.only:
        keys = [s.strip() for s in args.only.split(",") if s.strip()]
        dishes = [d for d in dishes if d["zh"] in keys]

    if args.clean:
        for d in dishes:
            cdir = OUT / d["zh"]
            if cdir.is_dir():
                for p in cdir.rglob("*"):
                    if p.suffix.lower() in IMG_EXT:
                        p.unlink()

    print(f"共 {len(dishes)} 道菜，每类目标 {args.per_class} 张", flush=True)
    t0, total = time.time(), 0
    for i, d in enumerate(dishes, 1):
        print(f"--- [{i}/{len(dishes)}] {d['zh']} ---", flush=True)
        try:
            total += scrape_one(d, args.per_class, args.pages, args.workers, args.min_side)
        except Exception as e:
            print(f"  失败 {d['zh']}: {type(e).__name__} {e}", flush=True)
        print(f"  累计 {total} 张，已用 {(time.time()-t0)/60:.1f} 分钟", flush=True)

    print(f"\n全部完成：{total} 张，用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
