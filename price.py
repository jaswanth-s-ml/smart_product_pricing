# =============================================================================
# Multimodal Product Price Prediction — single-cell pipeline
# text embeddings (Sentence Transformers) + image embeddings (CLIP)
# + metadata -> PCA fusion -> LightGBM (5-fold CV) -> SMAPE evaluation
# =============================================================================

import numpy as np
import pandas as pd
import requests
import torch
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt

from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.notebook import tqdm
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold

pd.set_option("display.max_colwidth", 80)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# ---------------- Config ----------------
DATA_DIR = "data"
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
IMAGE_DIR = os.path.join(DATA_DIR, "images")   # only used if image column holds local filenames
CACHE_DIR = "cache"
OUTPUT_DIR = "outputs"
for d in [CACHE_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)

ID_COL = "id"
TEXT_COLS = ["title", "description", "bullet_points"]
IMAGE_URL_COL = "image_link"
CATEGORICAL_COLS = ["brand", "category", "sub_category"]
NUMERIC_COLS = ["weight", "pack_count"]
TARGET_COL = "price"

TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"               # 512-dim
TEXT_EMBED_BATCH_SIZE = 64
IMAGE_EMBED_BATCH_SIZE = 32
IMAGE_DOWNLOAD_WORKERS = 8

USE_PCA = True
TEXT_PCA_DIM = 64
IMAGE_PCA_DIM = 64

LGBM_PARAMS = {
    "objective": "regression_l1",
    "metric": "None",
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "learning_rate": 0.03,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbosity": -1,
    "seed": 42,
}
NUM_BOOST_ROUND = 5000
EARLY_STOPPING_ROUNDS = 100
N_FOLDS = 5
RANDOM_STATE = 42
LOG_TARGET = True

# ---------------- Load data ----------------
train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)
print("train:", train_df.shape, " test:", test_df.shape)
display(train_df.head())

# ---------------- Text embeddings ----------------
def build_text_field(df, text_cols=TEXT_COLS):
    present_cols = [c for c in text_cols if c in df.columns]
    def _row_to_text(row):
        parts = [str(row[c]) for c in present_cols if pd.notna(row[c])]
        return " [SEP] ".join(parts) if parts else ""
    return df.apply(_row_to_text, axis=1)

def get_text_embeddings(df, cache_name, model_name=TEXT_MODEL_NAME, batch_size=TEXT_EMBED_BATCH_SIZE):
    cache_path = os.path.join(CACHE_DIR, f"text_emb_{cache_name}.npy")
    if os.path.exists(cache_path):
        print(f"Loading cached text embeddings: {cache_path}")
        return np.load(cache_path)
    texts = build_text_field(df).tolist()
    print(f"Encoding {len(texts)} texts with {model_name} ...")
    model = SentenceTransformer(model_name, device=DEVICE)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                               convert_to_numpy=True, normalize_embeddings=True)
    np.save(cache_path, embeddings)
    print(f"Saved -> {cache_path} shape={embeddings.shape}")
    return embeddings

train_text_emb = get_text_embeddings(train_df, cache_name="train")
test_text_emb = get_text_embeddings(test_df, cache_name="test")
print("Text embeddings:", train_text_emb.shape, test_text_emb.shape)

# ---------------- Image embeddings ----------------
BLANK_IMAGE = Image.new("RGB", (224, 224), color=(255, 255, 255))

def _load_one_image(ref):
    try:
        if isinstance(ref, str) and ref.startswith(("http://", "https://")):
            resp = requests.get(ref, timeout=10)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        else:
            path = ref if os.path.isabs(ref) else os.path.join(IMAGE_DIR, ref)
            img = Image.open(path).convert("RGB")
        return img
    except Exception:
        return BLANK_IMAGE

def _load_images_parallel(refs, workers=IMAGE_DOWNLOAD_WORKERS):
    images = [None] * len(refs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_load_one_image, ref): i for i, ref in enumerate(refs)}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Loading images"):
            idx = futures[fut]
            images[idx] = fut.result()
    return images

def get_image_embeddings(df, cache_name, model_name=CLIP_MODEL_NAME,
                          batch_size=IMAGE_EMBED_BATCH_SIZE, url_col=IMAGE_URL_COL):
    cache_path = os.path.join(CACHE_DIR, f"image_emb_{cache_name}.npy")
    if os.path.exists(cache_path):
        print(f"Loading cached image embeddings: {cache_path}")
        return np.load(cache_path)
    refs = df[url_col].fillna("").tolist()
    print(f"Loading {len(refs)} images ...")
    images = _load_images_parallel(refs)
    print(f"Encoding images with {model_name} on {DEVICE} ...")
    model = CLIPModel.from_pretrained(model_name).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    all_embeds = []
    with torch.no_grad():
        for i in tqdm(range(0, len(images), batch_size), desc="CLIP batches"):
            batch = images[i:i + batch_size]
            inputs = processor(images=batch, return_tensors="pt").to(DEVICE)
            feats = model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embeds.append(feats.cpu().numpy())
    embeddings = np.concatenate(all_embeds, axis=0)
    np.save(cache_path, embeddings)
    print(f"Saved -> {cache_path} shape={embeddings.shape}")
    return embeddings

train_img_emb = get_image_embeddings(train_df, cache_name="train")
test_img_emb = get_image_embeddings(test_df, cache_name="test")
print("Image embeddings:", train_img_emb.shape, test_img_emb.shape)

# ---------------- Categorical encoding ----------------
def encode_categoricals(train_df, other_dfs, cat_cols=CATEGORICAL_COLS):
    present_cols = [c for c in cat_cols if c in train_df.columns]
    encoders = {}
    train_encoded = np.zeros((len(train_df), len(present_cols)), dtype=np.float32)
    other_encoded = [np.zeros((len(d), len(present_cols)), dtype=np.float32) for d in other_dfs]
    for j, col in enumerate(present_cols):
        le = LabelEncoder()
        train_vals = train_df[col].fillna("unknown").astype(str)
        le.fit(list(train_vals) + ["unknown"])
        train_encoded[:, j] = le.transform(train_vals)
        for k, d in enumerate(other_dfs):
            vals = d[col].fillna("unknown").astype(str)
            vals = vals.apply(lambda v: v if v in le.classes_ else "unknown")
            other_encoded[k][:, j] = le.transform(vals)
        encoders[col] = le
    joblib.dump(encoders, os.path.join(CACHE_DIR, "cat_encoders.joblib"))
    return train_encoded, other_encoded, present_cols

train_cat, [test_cat], cat_cols = encode_categoricals(train_df, [test_df])
print("Categorical encoded:", train_cat.shape, cat_cols)

# ---------------- Feature fusion ----------------
def _fit_or_load_pca(embeddings, name, n_components, fit):
    pca_path = os.path.join(CACHE_DIR, f"pca_{name}.joblib")
    if fit:
        pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
        reduced = pca.fit_transform(embeddings)
        joblib.dump(pca, pca_path)
        print(f"{name} PCA -> {n_components} dims, explained variance = {pca.explained_variance_ratio_.sum():.3f}")
    else:
        pca = joblib.load(pca_path)
        reduced = pca.transform(embeddings)
    return reduced

def build_feature_matrix(text_emb, image_emb, df, cat_encoded, cat_cols, fit_pca, split_name):
    blocks, names = [], []
    if USE_PCA:
        text_feat = _fit_or_load_pca(text_emb, "text", TEXT_PCA_DIM, fit_pca)
        image_feat = _fit_or_load_pca(image_emb, "image", IMAGE_PCA_DIM, fit_pca)
    else:
        text_feat, image_feat = text_emb, image_emb
    blocks.append(text_feat); names += [f"text_pca_{i}" for i in range(text_feat.shape[1])]
    blocks.append(image_feat); names += [f"img_pca_{i}" for i in range(image_feat.shape[1])]
    blocks.append(cat_encoded); names += [f"cat_{c}" for c in cat_cols]
    numeric_present = [c for c in NUMERIC_COLS if c in df.columns]
    if numeric_present:
        numeric_vals = df[numeric_present].fillna(df[numeric_present].median()).to_numpy(dtype=np.float32)
        blocks.append(numeric_vals); names += [f"num_{c}" for c in numeric_present]
    text_len = df[TEXT_COLS[0]].fillna("").astype(str).str.len().to_numpy(dtype=np.float32).reshape(-1, 1)
    blocks.append(text_len); names.append("title_char_len")
    matrix = np.concatenate(blocks, axis=1)
    feat_df = pd.DataFrame(matrix, columns=names)
    print(f"{split_name} feature matrix shape: {feat_df.shape}")
    return feat_df

X_train = build_feature_matrix(train_text_emb, train_img_emb, train_df, train_cat, cat_cols, fit_pca=True, split_name="train")
X_test = build_feature_matrix(test_text_emb, test_img_emb, test_df, test_cat, cat_cols, fit_pca=False, split_name="test")
display(X_train.head())

# ---------------- SMAPE ----------------
def smape(y_true, y_pred, epsilon=1e-8):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred = np.clip(y_pred, a_min=0, a_max=None)
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denominator = np.where(denominator < epsilon, epsilon, denominator)
    return float(np.mean(numerator / denominator) * 100)

def lgbm_smape_eval(y_pred, dataset):
    y_true_log = dataset.get_label()
    y_true = np.expm1(y_true_log)
    y_pred_actual = np.expm1(y_pred)
    return "smape", smape(y_true, y_pred_actual), False

# ---------------- K-fold LightGBM training ----------------
y = train_df[TARGET_COL].to_numpy(dtype=np.float64)
y_transformed = np.log1p(y) if LOG_TARGET else y.copy()
cat_feature_names = [c for c in X_train.columns if c.startswith("cat_")]

kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
oof_preds = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))
models = []
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    print(f"\n===== Fold {fold + 1}/{N_FOLDS} =====")
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_transformed[train_idx], y_transformed[val_idx]

    train_set = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_feature_names)
    val_set = lgb.Dataset(X_val, label=y_val, reference=train_set, categorical_feature=cat_feature_names)

    model = lgb.train(
        params=LGBM_PARAMS,
        train_set=train_set,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[train_set, val_set],
        valid_names=["train", "val"],
        feval=lgbm_smape_eval,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=True), lgb.log_evaluation(period=200)],
    )

    val_pred_log = model.predict(X_val, num_iteration=model.best_iteration)
    val_pred = np.expm1(val_pred_log) if LOG_TARGET else val_pred_log
    oof_preds[val_idx] = val_pred

    fold_smape = smape(y[val_idx], val_pred)
    fold_scores.append(fold_smape)
    print(f"Fold {fold + 1} SMAPE: {fold_smape:.4f}")

    test_pred_log = model.predict(X_test, num_iteration=model.best_iteration)
    test_pred = np.expm1(test_pred_log) if LOG_TARGET else test_pred_log
    test_preds += test_pred / N_FOLDS
    models.append(model)

overall_smape = smape(y, oof_preds)
print(f"\n===== CV SMAPE: {overall_smape:.4f} | Fold mean: {np.mean(fold_scores):.4f} (+/- {np.std(fold_scores):.4f}) =====")

# ---------------- Feature importance ----------------
lgb.plot_importance(models[0], max_num_features=20, figsize=(8, 6), importance_type="gain")
plt.tight_layout()
plt.show()

# ---------------- Save models & submission ----------------
joblib.dump(models, os.path.join(OUTPUT_DIR, "lgbm_model_all_folds.joblib"))
models[0].save_model(os.path.join(OUTPUT_DIR, "lgbm_model.txt"))

submission = pd.DataFrame({ID_COL: test_df[ID_COL], TARGET_COL: test_preds})
submission.to_csv(os.path.join(OUTPUT_DIR, "submission.csv"), index=False)

oof_df = pd.DataFrame({ID_COL: train_df[ID_COL], "y_true": y, "y_pred": oof_preds})
oof_df.to_csv(os.path.join(OUTPUT_DIR, "oof_predictions.csv"), index=False)

print(f"Final CV SMAPE: {overall_smape:.4f}")
display(submission.head())

# ---------------- Inference helper for new/unseen data ----------------
def predict_new_data(input_csv, output_csv=os.path.join(OUTPUT_DIR, "predictions.csv")):
    df = pd.read_csv(input_csv)
    text_emb = get_text_embeddings(df, cache_name="inference")
    img_emb = get_image_embeddings(df, cache_name="inference")
    encoders = joblib.load(os.path.join(CACHE_DIR, "cat_encoders.joblib"))
    present_cols = [c for c in CATEGORICAL_COLS if c in encoders]
    cat_encoded = np.zeros((len(df), len(present_cols)), dtype=np.float32)
    for j, col in enumerate(present_cols):
        le = encoders[col]
        vals = df[col].fillna("unknown").astype(str) if col in df.columns else pd.Series(["unknown"] * len(df))
        vals = vals.apply(lambda v: v if v in le.classes_ else "unknown")
        cat_encoded[:, j] = le.transform(vals)
    X = build_feature_matrix(text_emb, img_emb, df, cat_encoded, present_cols, fit_pca=False, split_name="inference")
    fold_models = joblib.load(os.path.join(OUTPUT_DIR, "lgbm_model_all_folds.joblib"))
    preds_log = np.mean([m.predict(X, num_iteration=m.best_iteration) for m in fold_models], axis=0)
    preds = np.expm1(preds_log) if LOG_TARGET else preds_log
    preds = np.clip(preds, a_min=0, a_max=None)
    out = pd.DataFrame({ID_COL: df[ID_COL], "predicted_price": preds})
    out.to_csv(output_csv, index=False)
    print(f"Saved {len(out)} predictions to {output_csv}")
    return out

# Example: predict_new_data("data/new_products.csv")
