"""
ИСИТ — Практика №3
Задача: Классификация изображений — Кот или Собака?
Метод: Zero-shot image classification через HuggingFace Inference API
Провайдер 1: openai/clip-vit-base-patch32  (CLIP Base,  150M параметров)
Провайдер 2: openai/clip-vit-large-patch14 (CLIP Large, 400M параметров)
Автор: студент гр. 1

Запуск:
  pip install requests Pillow datasets
  python main.py        (токен HuggingFace введёте при запросе)
"""

import os, csv, time, base64, random, requests
from io import BytesIO
from pathlib import Path

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False

# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

HF_TOKEN = os.environ.get("HF_TOKEN", "")

MODEL_1 = {"id": "openai/clip-vit-base-patch32",
            "name": "CLIP ViT-B/32",
            "desc": "CLIP Base  (OpenAI) — 150M параметров, быстрый"}
MODEL_2 = {"id": "openai/clip-vit-large-patch14",
            "name": "CLIP ViT-L/14",
            "desc": "CLIP Large (OpenAI) — 400M параметров, точнее"}

CANDIDATE_LABELS = ["a photo of a cat", "a photo of a dog"]
LABEL_MAP        = {"a photo of a cat": "cat", "a photo of a dog": "dog"}

BASE_DIR   = Path(__file__).parent
IMG_DIR    = BASE_DIR / "images";   IMG_DIR.mkdir(exist_ok=True)
RES_DIR    = BASE_DIR / "results";  RES_DIR.mkdir(exist_ok=True)

# ── Нетривиальные случаи — источники ─────────────────────────────────────────
#   dog.ceo    : бесплатный API без ключа, конкретные породы
#   thecatapi  : бесплатный API без ключа, конкретные породы

HARD_CASES = [
    # Сложные КОТЫ — thecatapi.com (breed_id)
    {"id": 101, "true_label": "cat", "source": "catapi", "breed": "mcoo",
     "note": "Мейн-кун — огромный кот (похож на собаку)"},
    {"id": 102, "true_label": "cat", "source": "catapi", "breed": "sphy",
     "note": "Сфинкс — лысый кот (нет шерсти)"},
    {"id": 103, "true_label": "cat", "source": "catapi", "breed": "beng",
     "note": "Бенгальский кот — леопардовый окрас"},
    {"id": 104, "true_label": "cat", "source": "catapi", "breed": "sfol",
     "note": "Шотландский вислоухий — необычная форма ушей"},
    {"id": 105, "true_label": "cat", "source": "catapi", "breed": "abys",
     "note": "Абиссинский кот — дикий вид, похож на пуму"},
    # Сложные СОБАКИ — dog.ceo API
    {"id": 106, "true_label": "dog", "source": "dogapi", "breed": "chow",
     "note": "Чау-чау — похож на льва/медведя"},
    {"id": 107, "true_label": "dog", "source": "dogapi", "breed": "shiba",
     "note": "Сиба-ину — похож на лису"},
    {"id": 108, "true_label": "dog", "source": "dogapi", "breed": "samoyed",
     "note": "Самоед — белый, похож на медведя"},
    {"id": 109, "true_label": "dog", "source": "dogapi", "breed": "newfoundland",
     "note": "Ньюфаундленд — огромная тёмная собака"},
    {"id": 110, "true_label": "dog", "source": "dogapi", "breed": "pug",
     "note": "Мопс — необычная приплюснутая морда"},
]

# ══════════════════════════════════════════════════════════════════════════════
# 1. ЗАГРУЗКА ПРОСТЫХ СЛУЧАЕВ (HuggingFace datasets)
# ══════════════════════════════════════════════════════════════════════════════

def load_simple_cases(n_per_class: int = 10) -> list:
    """Загружает n_per_class котов и собак из стандартного HF-датасета."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ⚠ Нет библиотеки datasets. Запустите: pip install datasets")
        return []

    print("  Датасет: Bingsu/Cat_and_Dog (HuggingFace Hub)...")
    print("  Первый запуск ~1–2 мин, потом из кэша.")
    try:
        ds = load_dataset("Bingsu/Cat_and_Dog", split="train")
    except Exception as e:
        print(f"  ⚠ Ошибка загрузки датасета: {e}")
        return []

    cats = [x for x in ds if x["labels"] == 0]
    dogs = [x for x in ds if x["labels"] == 1]
    random.seed(42)
    picked = random.sample(cats, min(n_per_class, len(cats))) + \
             random.sample(dogs, min(n_per_class, len(dogs)))

    items = []
    for i, x in enumerate(picked, start=1):
        label = "cat" if x["labels"] == 0 else "dog"
        items.append({
            "id": i, "true_label": label, "difficulty": "simple",
            "note": f"Простой #{i} ({label})",
            "pil_image": x["image"],
        })
    return items


def save_pil_to_disk(item: dict):
    """Сохраняет PIL-изображение датасета в images/."""
    p = IMG_DIR / f"img_{item['id']:03d}_{item['true_label']}_simple.jpg"
    if not p.exists():
        bts = pil_to_bytes(item["pil_image"])
        p.write_bytes(bts)
    item["path"] = p

# ══════════════════════════════════════════════════════════════════════════════
# 2. ЗАГРУЗКА НЕТРИВИАЛЬНЫХ СЛУЧАЕВ (dog.ceo + thecatapi)
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_bytes(url: str, timeout: int = 20) -> bytes | None:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200 and len(r.content) > 2000:
            return r.content
        print(f"      HTTP {r.status_code}, size={len(r.content)}")
    except Exception as e:
        print(f"      Ошибка: {e}")
    return None


def download_dog(breed: str) -> bytes | None:
    """dog.ceo/api — одно изображение конкретной породы."""
    r = requests.get(f"https://dog.ceo/api/breed/{breed}/images/random", timeout=10)
    if r.status_code == 200:
        img_url = r.json().get("message", "")
        if img_url:
            return _fetch_bytes(img_url)
    print(f"      dog.ceo API ошибка {r.status_code}")
    return None


def download_cat(breed_id: str) -> bytes | None:
    """thecatapi.com — одно изображение конкретной породы."""
    r = requests.get(
        f"https://api.thecatapi.com/v1/images/search?breed_ids={breed_id}&limit=1",
        timeout=10
    )
    if r.status_code == 200:
        data = r.json()
        if data:
            return _fetch_bytes(data[0]["url"])
    print(f"      thecatapi API ошибка {r.status_code}")
    return None


def load_hard_cases() -> list:
    """Скачивает нетривиальные случаи через внешние API."""
    items = []
    for hc in HARD_CASES:
        print(f"  ↓ {hc['note']}")
        path = IMG_DIR / f"img_{hc['id']:03d}_{hc['true_label']}_hard.jpg"

        if path.exists() and path.stat().st_size > 2000:
            print(f"    ✓ кэш")
        else:
            if hc["source"] == "dogapi":
                raw = download_dog(hc["breed"])
            else:
                raw = download_cat(hc["breed"])

            if raw:
                path.write_bytes(raw)
                print(f"    ✓ загружено ({len(raw)//1024}KB)")
            else:
                print(f"    ✗ пропущено")
                continue

        items.append({
            "id":         hc["id"],
            "true_label": hc["true_label"],
            "difficulty": "hard",
            "note":       hc["note"],
            "path":       path,
        })
        time.sleep(0.5)
    return items

# ══════════════════════════════════════════════════════════════════════════════
# 3. ПОДГОТОВКА ИЗОБРАЖЕНИЙ
# ══════════════════════════════════════════════════════════════════════════════

def pil_to_bytes(img, max_size=(512, 512)) -> bytes:
    if PIL_OK:
        img = img.convert("RGB")
        img.thumbnail(max_size, Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    raise RuntimeError("PIL не установлен")


def item_to_bytes(item: dict) -> bytes:
    if "pil_image" in item and "path" not in item:
        return pil_to_bytes(item["pil_image"])
    if "path" in item:
        if PIL_OK:
            return pil_to_bytes(Image.open(item["path"]))
        return item["path"].read_bytes()
    raise ValueError(f"Нет изображения для id={item['id']}")

# ══════════════════════════════════════════════════════════════════════════════
# 4. HuggingFace INFERENCE API
# ══════════════════════════════════════════════════════════════════════════════

def hf_zero_shot(img_bytes: bytes, model_id: str,
                 labels: list, token: str, retries: int = 3) -> list | None:
    """POST https://api-inference.huggingface.co/models/{model_id}"""
    url     = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "inputs":     base64.b64encode(img_bytes).decode(),
        "parameters": {"candidate_labels": labels},
    }
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            if r.status_code == 503:
                wait = r.json().get("estimated_time", 20)
                print(f"      ⏳ Модель прогревается ({min(wait,30):.0f}с)...")
                time.sleep(min(wait, 30)); continue
            if r.status_code == 429:
                print("      ⚡ Rate limit, ждём 60с..."); time.sleep(60); continue
            if r.status_code == 200:
                res = r.json()
                if isinstance(res, list):
                    return res[0] if isinstance(res[0], list) else res
            print(f"      ⚠ HTTP {r.status_code}: {r.text[:150]}")
        except Exception as e:
            print(f"      ⚠ {e}")
        if attempt < retries - 1:
            time.sleep(3 * (attempt + 1))
    return None


def parse_pred(result: list | None) -> tuple[str | None, float]:
    if not result:
        return None, 0.0
    top = max(result, key=lambda x: x.get("score", 0))
    raw, score = top.get("label", ""), top.get("score", 0.0)
    if raw in LABEL_MAP:
        return LABEL_MAP[raw], score
    for k, v in LABEL_MAP.items():
        if v in raw.lower():
            return v, score
    return None, score

# ══════════════════════════════════════════════════════════════════════════════
# 5. МЕТРИКИ
# ══════════════════════════════════════════════════════════════════════════════

def metrics(results: list, pos: str = "cat") -> dict:
    n = len(results)
    if n == 0:
        return dict(accuracy=0, precision=0, recall=0, f1=0,
                    total=0, correct=0, failed=0, tp=0, fp=0, fn=0, tn=0)
    correct = sum(1 for r in results if r["pred"] == r["true"])
    tp = sum(1 for r in results if r["pred"] == pos and r["true"] == pos)
    fp = sum(1 for r in results if r["pred"] == pos and r["true"] != pos)
    fn = sum(1 for r in results if r["pred"] != pos and r["true"] == pos)
    tn = sum(1 for r in results if r["pred"] != pos and r["true"] != pos)
    pr = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    return dict(accuracy=correct/n, precision=pr, recall=rc, f1=f1,
                total=n, correct=correct, failed=sum(1 for r in results if r["pred"] is None),
                tp=tp, fp=fp, fn=fn, tn=tn)

# ══════════════════════════════════════════════════════════════════════════════
# 6. ЗАПУСК КЛАССИФИКАЦИИ
# ══════════════════════════════════════════════════════════════════════════════

def classify_all(model: dict, items: list, token: str) -> list:
    print(f"\n  ── {model['name']} ({model['desc']}) ──")
    print("  " + "-" * 60)
    results = []
    for i, item in enumerate(items):
        try:
            bts = item_to_bytes(item)
        except Exception as e:
            print(f"  [{'!':>3}] {item['note'][:35]:<35} ПРОПУСК: {e}")
            continue

        res  = hf_zero_shot(bts, model["id"], CANDIDATE_LABELS, token)
        pred, conf = parse_pred(res)
        ok   = pred == item["true_label"]
        icon = "✓" if ok else ("?" if pred is None else "✗")
        tag  = "[!]" if item["difficulty"] == "hard" else "   "

        print(f"  {icon} {tag} [{i+1:2d}] {item['note'][:35]:<35} "
              f"истина={item['true_label']:<3}  предск={str(pred):<3}  ({conf:.1%})")

        results.append({"id": item["id"], "note": item["note"],
                        "difficulty": item["difficulty"], "true": item["true_label"],
                        "pred": pred, "confidence": conf, "correct": ok})
        time.sleep(1.0)
    return results

# ══════════════════════════════════════════════════════════════════════════════
# 7. ВЫВОД И СОХРАНЕНИЕ
# ══════════════════════════════════════════════════════════════════════════════

def print_comparison(r1, r2, m1, m2):
    met1, met2 = metrics(r1), metrics(r2)

    def w(v1, v2): return "← лучше" if v1 > v2 else ("→ лучше" if v2 > v1 else "= равно")

    sep = "=" * 72
    print(f"\n{sep}")
    print("  СРАВНЕНИЕ МОДЕЛЕЙ")
    print(sep)
    print(f"  {'Метрика':<18} {m1['name']:<24} {m2['name']:<24} Вывод")
    print("-" * 72)
    for name, key in [("Accuracy","accuracy"),("Precision","precision"),
                      ("Recall","recall"),("F1-score","f1")]:
        v1, v2 = met1[key], met2[key]
        print(f"  {name:<18} {v1*100:>6.1f}%             {v2*100:>6.1f}%             {w(v1,v2)}")
    print("-" * 72)
    print(f"  {'Правильных':<18} {met1['correct']}/{met1['total']}"
          f"               {met2['correct']}/{met2['total']}")
    print(f"  {'TP/FP/FN/TN':<18} {met1['tp']}/{met1['fp']}/{met1['fn']}/{met1['tn']}"
          f"           {met2['tp']}/{met2['fp']}/{met2['fn']}/{met2['tn']}")
    print(sep)

    # Нетривиальные отдельно
    h1 = [r for r in r1 if r["difficulty"] == "hard"]
    h2 = [r for r in r2 if r["difficulty"] == "hard"]
    if h1:
        mh1, mh2 = metrics(h1), metrics(h2)
        print(f"\n  Нетривиальные ({len(h1)} шт.):")
        print(f"  {m1['name']}: Accuracy={mh1['accuracy']*100:.1f}%  "
              f"F1={mh1['f1']*100:.1f}%")
        print(f"  {m2['name']}: Accuracy={mh2['accuracy']*100:.1f}%  "
              f"F1={mh2['f1']*100:.1f}%")
    return met1, met2


def save_csv(r1, r2, m1, m2, path):
    cols = ["id","note","difficulty","true",
            f"pred_{m1['name']}",f"conf_{m1['name']}",f"ok_{m1['name']}",
            f"pred_{m2['name']}",f"conf_{m2['name']}",f"ok_{m2['name']}"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for a, b in zip(r1, r2):
            w.writerow({
                "id": a["id"], "note": a["note"],
                "difficulty": a["difficulty"], "true": a["true"],
                f"pred_{m1['name']}": a["pred"],
                f"conf_{m1['name']}": f"{a['confidence']:.4f}",
                f"ok_{m1['name']}":   int(a["correct"]),
                f"pred_{m2['name']}": b["pred"],
                f"conf_{m2['name']}": f"{b['confidence']:.4f}",
                f"ok_{m2['name']}":   int(b["correct"]),
            })
    print(f"\n  CSV сохранён: {path}")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Токен
    token = HF_TOKEN
    if not token:
        print("=" * 65)
        print("  Нужен бесплатный токен HuggingFace!")
        print("  hf.co → Settings → Access Tokens → New Token (Read)")
        print("=" * 65)
        token = input("  Токен hf_...: ").strip()
        if not token:
            print("❌ Токен не введён."); return

    print("\n" + "=" * 65)
    print("  ИСИТ | Практика №3 | 🐱 Кот vs 🐶 Собака")
    print("=" * 65)
    print(f"  Провайдер 1: {MODEL_1['desc']}")
    print(f"  Провайдер 2: {MODEL_2['desc']}")

    # ── Шаг 1: Простые случаи ────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  [1/4] Простые случаи — HuggingFace datasets (cats_vs_dogs)")
    print(f"{'─'*65}")
    simple = load_simple_cases(n_per_class=10)
    for item in simple:
        save_pil_to_disk(item)
    print(f"  Загружено: {len(simple)} (10 котов + 10 собак)")

    # ── Шаг 2: Нетривиальные случаи ─────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  [2/4] Нетривиальные случаи — dog.ceo API + thecatapi.com")
    print(f"{'─'*65}")
    hard = load_hard_cases()
    print(f"  Загружено: {len(hard)}/10 нетривиальных")

    all_items = simple + hard
    n_cats = sum(1 for x in all_items if x["true_label"] == "cat")
    n_dogs = sum(1 for x in all_items if x["true_label"] == "dog")
    print(f"\n  Итого: {len(all_items)} изображений  "
          f"(котов={n_cats}, собак={n_dogs}, "
          f"простых={len(simple)}, нетривиальных={len(hard)})")

    if len(all_items) < 5:
        print("❌ Слишком мало изображений. Проверьте pip install datasets"); return

    # ── Шаг 3: Классификация ────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  [3/4] Классификация — {MODEL_1['name']}")
    print(f"{'─'*65}")
    res1 = classify_all(MODEL_1, all_items, token)

    print(f"\n{'─'*65}")
    print(f"  [3/4] Классификация — {MODEL_2['name']}")
    print(f"{'─'*65}")
    res2 = classify_all(MODEL_2, all_items, token)

    # ── Шаг 4: Метрики ──────────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  [4/4] Сравнение метрик")
    met1, met2 = print_comparison(res1, res2, MODEL_1, MODEL_2)

    save_csv(res1, res2, MODEL_1, MODEL_2, RES_DIR / "results.csv")

    best = MODEL_1["name"] if met1["f1"] >= met2["f1"] else MODEL_2["name"]
    print(f"\n  🏆 Лучшая модель (F1): {best}")
    print(f"  Файлы: {BASE_DIR}\n")


if __name__ == "__main__":
    main()
