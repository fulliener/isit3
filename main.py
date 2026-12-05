"""
ИСИТ — Практика №3
Задача: Классификация изображений — Кот или Собака?
Метод: Классификация изображений (ImageNet-1k -> cat/dog) локально через ONNX Runtime
Провайдер 1: Xenova/resnet-50         (ResNet-50, 25M параметров, CNN)
Провайдер 2: Xenova/vit-base-patch16-224 (ViT-Base,  86M параметров, Transformer)
Акперов Руслан Горхмазович БСМО-11-26

Запуск:
  pip install requests Pillow numpy onnxruntime
  python main.py
"""

import os, csv, json, time, random, requests
from io import BytesIO
from pathlib import Path

try:
    import numpy as np
    import onnxruntime as ort
    ONNX_OK = True
except ImportError:
    ONNX_OK = False

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False

# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

BASE_DIR   = Path(__file__).parent
IMG_DIR    = BASE_DIR / "images";   IMG_DIR.mkdir(exist_ok=True)
RES_DIR    = BASE_DIR / "results";  RES_DIR.mkdir(exist_ok=True)
MODELS_DIR = BASE_DIR / "models";   MODELS_DIR.mkdir(exist_ok=True)

MODEL_1 = {
    "id": "Xenova/resnet-50",
    "name": "ResNet-50",
    "desc": "ResNet-50 (Microsoft) — 25M параметров, свёрточная (CNN)",
    "crop_pct": 0.875,
    "resample": "bicubic",
    "mean": [0.485, 0.456, 0.406],
    "std":  [0.229, 0.224, 0.225],
}
MODEL_2 = {
    "id": "Xenova/vit-base-patch16-224",
    "name": "ViT-Base/16",
    "desc": "ViT Base (Google) — 86M параметров, трансформер",
    "crop_pct": None,
    "resample": "bilinear",
    "mean": [0.5, 0.5, 0.5],
    "std":  [0.5, 0.5, 0.5],
}

# Границы классов ImageNet-1k: 151..268 — породы собак, 281..285 — домашние кошки
IMAGENET_DOG_IDS = range(151, 269)
IMAGENET_CAT_IDS = range(281, 286)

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
# 1. ЗАГРУЗКА ПРОСТЫХ СЛУЧАЕВ (HuggingFace Datasets Server / datasets)
# ══════════════════════════════════════════════════════════════════════════════

def _load_simple_from_server(n_per_class: int) -> list:
    """Загружает n_per_class котов и собак через HuggingFace Datasets Server API."""
    base = "https://datasets-server.huggingface.co/rows?dataset=Bingsu/Cat_and_Dog&config=default&split=train"
    r_cats = requests.get(f"{base}&offset=0&length=50", timeout=20)
    r_dogs = requests.get(f"{base}&offset=4000&length=50", timeout=20)
    if r_cats.status_code != 200 or r_dogs.status_code != 200:
        raise RuntimeError(f"Datasets Server HTTP {r_cats.status_code}/{r_dogs.status_code}")

    cats = [row["row"] for row in r_cats.json().get("rows", []) if row["row"].get("labels") == 0]
    dogs = [row["row"] for row in r_dogs.json().get("rows", []) if row["row"].get("labels") == 1]

    random.seed(42)
    picked = random.sample(cats, min(n_per_class, len(cats))) + \
             random.sample(dogs, min(n_per_class, len(dogs)))

    items = []
    for i, row in enumerate(picked, start=1):
        label = "cat" if row["labels"] == 0 else "dog"
        path = IMG_DIR / f"img_{i:03d}_{label}_simple.jpg"
        if not (path.exists() and path.stat().st_size > 2000):
            img_url = row["image"]["src"]
            raw = _fetch_bytes(img_url)
            if not raw:
                continue
            path.write_bytes(raw)
        items.append({
            "id": i, "true_label": label, "difficulty": "simple",
            "note": f"Простой #{i} ({label})",
            "path": path,
        })
    return items


def load_simple_cases(n_per_class: int = 10) -> list:
    """Загружает n_per_class котов и собак (кэш -> Datasets Server -> datasets)."""
    expected = [(i, "cat" if i <= n_per_class else "dog") for i in range(1, 2 * n_per_class + 1)]
    cached = []
    for i, label in expected:
        p = IMG_DIR / f"img_{i:03d}_{label}_simple.jpg"
        if p.exists() and p.stat().st_size > 2000:
            cached.append({
                "id": i, "true_label": label, "difficulty": "simple",
                "note": f"Простой #{i} ({label})",
                "path": p,
            })
    if len(cached) == len(expected):
        print(f"  ✓ Все {len(cached)} простых изображений загружены из кэша")
        return cached

    print("  Датасет: Bingsu/Cat_and_Dog (HuggingFace Datasets Server)...")
    try:
        items = _load_simple_from_server(n_per_class)
        if items:
            return items
    except Exception as e:
        print(f"  ⚠ Datasets Server недоступен ({e}), пробую библиотеку datasets...")

    try:
        from datasets import load_dataset
    except ImportError:
        print("  ⚠ Нет библиотеки datasets. Запустите: pip install datasets")
        return cached

    try:
        ds = load_dataset("Bingsu/Cat_and_Dog", split="train")
    except Exception as e:
        print(f"  ⚠ Ошибка загрузки датасета: {e}")
        return cached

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
    if "path" in item:
        return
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
# 4. ЛОКАЛЬНЫЙ ИНФЕРЕНС МОДЕЛЕЙ (ONNX Runtime)
# ══════════════════════════════════════════════════════════════════════════════

def _download_file(url: str, dest: Path, label: str):
    """Скачивает файл потоком во временный файл и переименовывает по завершении."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  ↓ Скачивание {label}...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        got = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        print(f"    ✓ готово ({got // (1024*1024)} MB)" if total >= 1024*1024 else f"    ✓ готово")
    tmp.replace(dest)


def ensure_onnx_model(model_id: str) -> tuple[Path, Path]:
    """Скачивает и кэширует config.json и onnx/model_quantized.onnx модели с HF Hub."""
    mdir = MODELS_DIR / model_id.replace("/", "__")
    mdir.mkdir(parents=True, exist_ok=True)
    cfg_path  = mdir / "config.json"
    onnx_path = mdir / "model_quantized.onnx"

    if not cfg_path.exists() or cfg_path.stat().st_size < 100:
        _download_file(f"https://huggingface.co/{model_id}/resolve/main/config.json",
                       cfg_path, f"{model_id}/config.json")
    if not onnx_path.exists() or onnx_path.stat().st_size < 100000:
        _download_file(f"https://huggingface.co/{model_id}/resolve/main/onnx/model_quantized.onnx",
                       onnx_path, f"{model_id}/model_quantized.onnx")
    return cfg_path, onnx_path


def load_id2label(cfg_path: Path) -> tuple[dict[str, str], set[str], set[str]]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    id2l = cfg.get("id2label", {})
    cats = {id2l[str(i)] for i in IMAGENET_CAT_IDS if str(i) in id2l}
    dogs = {id2l[str(i)] for i in IMAGENET_DOG_IDS if str(i) in id2l}
    return id2l, cats, dogs


def preprocess_image(img_bytes: bytes, model: dict) -> "np.ndarray":
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    resample = Image.BICUBIC if model["resample"] == "bicubic" else Image.BILINEAR
    if model["crop_pct"]:
        target_short = int(round(224 / model["crop_pct"]))
        w, h = img.size
        if w <= h:
            nw, nh = target_short, int(round(h * target_short / w))
        else:
            nw, nh = int(round(w * target_short / h)), target_short
        img = img.resize((nw, nh), resample)
        left = (nw - 224) // 2
        top  = (nh - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
    else:
        img = img.resize((224, 224), resample)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(model["mean"], dtype=np.float32)
    std  = np.array(model["std"],  dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def onnx_classify(session: "ort.InferenceSession", input_name: str,
                  id2label: dict[str, str], img_bytes: bytes,
                  model: dict, top_k: int = 5) -> list[dict]:
    x = preprocess_image(img_bytes, model)
    logits = session.run(None, {input_name: x})[0][0]
    logits = logits - np.max(logits)
    probs = np.exp(logits) / np.sum(np.exp(logits))
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [{"label": id2label[str(int(idx))], "score": float(probs[idx])} for idx in top_idx]


def parse_pred(result: list | None, cat_labels: set[str],
               dog_labels: set[str]) -> tuple[str | None, float, str]:
    if not result:
        return None, 0.0, ""
    top = max(result, key=lambda x: x.get("score", 0))
    top_label = top.get("label", "")

    cat_score = sum(x.get("score", 0.0) for x in result if x.get("label") in cat_labels)
    dog_score = sum(x.get("score", 0.0) for x in result if x.get("label") in dog_labels)

    if cat_score == 0.0 and dog_score == 0.0:
        return None, 0.0, top_label
    if cat_score >= dog_score:
        return "cat", cat_score, top_label
    return "dog", dog_score, top_label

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

def classify_all(model: dict, items: list) -> list:
    print(f"\n  ── {model['name']} ({model['desc']}) ──")
    print("  " + "-" * 60)
    cfg_path, onnx_path = ensure_onnx_model(model["id"])
    id2label, cat_labels, dog_labels = load_id2label(cfg_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    results = []
    for i, item in enumerate(items):
        try:
            bts = item_to_bytes(item)
        except Exception as e:
            print(f"  [{'!':>3}] {item['note'][:35]:<35} ПРОПУСК: {e}")
            continue

        res = onnx_classify(session, input_name, id2label, bts, model)
        pred, conf, raw_lbl = parse_pred(res, cat_labels, dog_labels)
        ok   = pred == item["true_label"]
        icon = "✓" if ok else ("?" if pred is None else "✗")
        tag  = "[!]" if item["difficulty"] == "hard" else "   "
        raw_short = f" [{raw_lbl.split(',')[0]}]" if raw_lbl else ""

        print(f"  {icon} {tag} [{i+1:2d}] {item['note'][:35]:<35} "
              f"истина={item['true_label']:<3}  предск={str(pred):<4} ({conf:.1%}){raw_short}")

        results.append({"id": item["id"], "note": item["note"],
                        "difficulty": item["difficulty"], "true": item["true_label"],
                        "pred": pred, "confidence": conf, "correct": ok})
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
    if not ONNX_OK or not PIL_OK:
        print("❌ Необходимы библиотеки: pip install requests Pillow numpy onnxruntime")
        return

    print("\n" + "=" * 65)
    print("  ИСИТ | Практика №3 | 🐱 Кот vs 🐶 Собака (ONNX локально)")
    print("=" * 65)
    print(f"  Модель 1: {MODEL_1['desc']}")
    print(f"  Модель 2: {MODEL_2['desc']}")

    # ── Шаг 1: Простые случаи ────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  [1/4] Простые случаи — HuggingFace (Bingsu/Cat_and_Dog)")
    print(f"{'─'*65}")
    simple = load_simple_cases(n_per_class=10)
    for item in simple:
        save_pil_to_disk(item)
    n_sc = sum(1 for x in simple if x["true_label"] == "cat")
    n_sd = sum(1 for x in simple if x["true_label"] == "dog")
    print(f"  Загружено: {len(simple)} ({n_sc} котов + {n_sd} собак)")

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
        print("❌ Слишком мало изображений. Проверьте подключение к интернету."); return

    # ── Шаг 3: Классификация ────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  [3/4] Классификация — {MODEL_1['name']}")
    print(f"{'─'*65}")
    res1 = classify_all(MODEL_1, all_items)

    print(f"\n{'─'*65}")
    print(f"  [3/4] Классификация — {MODEL_2['name']}")
    print(f"{'─'*65}")
    res2 = classify_all(MODEL_2, all_items)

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
