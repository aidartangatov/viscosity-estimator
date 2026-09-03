"""Fine-tune a fusion of the ESP-based ResNet3D structural branch with frozen
ESM2 sequence embeddings, on the lineage-aware folds. Reports metrics in the
same predictions.csv/metrics.json schema as run_cv_resnet.py,
finetune_ssl_resnet.py and quannet.baselines.esm2.run, so all four are
directly comparable.

Why fuse instead of pick a winner: on the 56-antibody labeled set, ESM2
(frozen embeddings) + RidgeCV (spearman 0.876) has beaten every ResNet3D
variant tried so far. The fusion head lets the model learn how much to
weight the structural (ESP) vs. sequence (ESM2) signal per prediction,
instead of treating them as competing baselines.

ESM2 embeddings are NOT recomputed here - they're read from the cache
already built by `quannet.baselines.esm2.run` (default:
runs/esm2_baseline_lineage/embeddings.pt, keyed f"{entity}::H"/f"{entity}::L").
Missing entities are embedded lazily by that same baseline's helpers -
importing `quannet.baselines.esm2.sequences` (Bio.PDB) only inside that
fallback path, since it's not installed in docker/ssl/Dockerfile's image and
is never exercised for the current fully-cached 56-antibody set.

Run (in the `phabnet` env):
  python scripts/finetune_fusion.py
  python scripts/finetune_fusion.py --clearml-ssl-checkpoint 20bb6d89361f4e1eba8977d5b0a5613f
  python scripts/finetune_fusion.py --freeze_esp_encoder
"""
from pathlib import Path
from collections import defaultdict
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_absolute_error
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch.callbacks import EarlyStopping

import sys
import json
import numpy as np
import torch
import pandas as pd
import argparse
import lightning as L
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quannet.dataset import QuanSampler  # noqa: E402
from quannet.ssl.clearml_utils import (  # noqa: E402
    init_task,
    add_clearml_args,
    resolve_data_dirs,
    ClearMLMetricsLogger,
    resolve_ssl_checkpoint,
    resolve_ssl_architecture,
)
from quannet.models.fusion.model import FusionModel, ESM2_H_L_DIM  # noqa: E402
from quannet.baselines.esm2.embed import load_embeddings, save_embeddings  # noqa: E402


def index_cache(cache_root: Path) -> dict:
    """Map Entity -> sorted list of its augmentation .npy paths."""
    idx = defaultdict(list)
    for npy in Path(cache_root).rglob('*.npy'):
        idx[npy.parent.name].append(npy)
    return {e: sorted(paths) for e, paths in idx.items()}


def build_esm_features(entities, embeddings_path: Path, structures_dir: Path = None) -> dict:
    """Return {entity: 2560-dim H+L-concatenated ESM2 embedding}.

    Reads the cache built by quannet.baselines.esm2.run; embeds any entity
    missing from it (lazily, so Bio.PDB/transformers only get imported when
    this fallback actually runs) and appends it to the cache on disk.
    """
    embeddings = load_embeddings(embeddings_path) if embeddings_path.exists() else {}
    missing = [e for e in entities if f'{e}::H' not in embeddings or f'{e}::L' not in embeddings]
    if missing:
        if structures_dir is None:
            raise ValueError(
                f'{len(missing)} entities missing from {embeddings_path} and no --structures_dir '
                f'given to embed them: {missing}'
            )
        from quannet.baselines.esm2.embed import DEFAULT_MODEL, embed_sequences
        from quannet.baselines.esm2.sequences import HEAVY_LIGHT, extract_chain_sequences

        chain_seqs = {}
        for ent in missing:
            seqs = extract_chain_sequences(structures_dir / f'{ent}.pdb')
            for chain_id in HEAVY_LIGHT:
                chain_seqs[f'{ent}::{chain_id}'] = seqs[chain_id]
        embeddings.update(embed_sequences(chain_seqs, model_name=DEFAULT_MODEL))
        save_embeddings(embeddings, embeddings_path)
        print(f'Embedded {len(missing)} entities missing from the cache; saved back to {embeddings_path}')

    return {ent: torch.cat([embeddings[f'{ent}::H'], embeddings[f'{ent}::L']]) for ent in entities}


def build_tensors(entities, target_map, cache_idx, esm_features, n_aug):
    """Stack ESP augmentations + the matching (repeated) ESM2 vector per entity.

    Returns (X_esp, X_esm, y, structure_ids) - same convention as
    finetune_ssl_resnet.py's build_tensors, with an added X_esm tensor whose
    rows line up 1:1 with X_esp's (an entity's ESM2 vector is repeated across
    all of its augmentations).
    """
    esp_arrays, esm_vecs, targets, sids = [], [], [], []
    for i, ent in enumerate(entities):
        files = cache_idx[ent][:n_aug]
        if len(files) < n_aug:
            raise ValueError(f'{ent}: only {len(files)} augmentations cached, need {n_aug}')
        for f in files:
            esp_arrays.append(np.load(f))
            esm_vecs.append(esm_features[ent])
            targets.append(target_map[ent])
            sids.append(i)
    X_esp = np.expand_dims(np.stack(esp_arrays), 1).astype('float32')
    return (
        torch.from_numpy(X_esp),
        torch.stack(esm_vecs).float(),
        torch.tensor(targets, dtype=torch.float32).view(-1, 1),
        np.array(sids),
    )


class FusionDataset(Dataset):
    def __init__(self, x_esp, x_esm, y):
        self.x_esp, self.x_esm, self.y = x_esp, x_esm, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return (self.x_esp[index], self.x_esm[index]), self.y[index]


class FusionLitModel(L.LightningModule):
    """Mirrors quannet.tasks.LitModel's huber_loss/Adam training loop for a
    two-input (x_esp, x_esm) model - kept local rather than generalizing
    LitModel for this one caller, same as finetune_ssl_resnet.py's
    FrozenEncoderModel.
    """

    def __init__(self, model, lr: float, weight_decay: float):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay

    def training_step(self, batch, batch_idx):
        (x_esp, x_esm), y = batch
        loss = F.huber_loss(self.model(x_esp, x_esm), y)
        self.log_dict({'train_loss': loss})
        return loss

    def validation_step(self, batch, batch_idx):
        (x_esp, x_esm), y = batch
        loss = F.huber_loss(self.model(x_esp, x_esm), y)
        self.log_dict({'val_loss': loss})

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)


@torch.no_grad()
def predict_per_entity(model, X_esp, X_esm, sids, batch_size, device):
    """Mean-pool augmentation predictions back to one value per entity (ordered)."""
    model.eval().to(device)
    preds = []
    for i in range(0, len(X_esp), batch_size):
        out = model(X_esp[i : i + batch_size].to(device), X_esm[i : i + batch_size].to(device))
        preds.append(out.cpu().numpy().ravel())
    preds = np.concatenate(preds)
    n_entities = sids.max() + 1
    return np.array([preds[sids == s].mean() for s in range(n_entities)])


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset_csv', type=Path, default=root / 'datasets' / 'full_dataset' / 'dataset.csv')
    ap.add_argument('--cv_folds', type=Path, default=root / 'datasets' / 'full_dataset' / 'cv_folds.csv')
    ap.add_argument('--cache_root', type=Path, default=root / 'runs' / 'train2_fixed' / 'artefacts')
    ap.add_argument(
        '--esm_embeddings',
        type=Path,
        default=root / 'runs' / 'esm2_baseline_lineage' / 'embeddings.pt',
        help='cache built by quannet.baselines.esm2.run; entities missing from it are embedded '
        'on the fly if --structures_dir is given.',
    )
    ap.add_argument(
        '--clearml-esm-dataset',
        default=None,
        metavar='DATASET_PROJECT/DATASET_NAME|DATASET_ID',
        help='pull --esm_embeddings from a ClearML Dataset instead of a local path (the file is '
        'tiny - upload it once with scripts/upload_clearml_dataset.py).',
    )
    ap.add_argument(
        '--structures_dir',
        type=Path,
        default=root / 'datasets' / 'full_dataset' / 'full_dataset',
        help='only used to embed entities missing from --esm_embeddings',
    )
    ap.add_argument(
        '--ssl_checkpoint',
        type=Path,
        default=None,
        help='encoder.pt from quannet.ssl.pretrain to initialize the ESP branch; omit for from-scratch',
    )
    ap.add_argument(
        '--clearml-ssl-checkpoint',
        default=None,
        metavar='TASK_ID',
        help="pull the ESP encoder from this ClearML pretrain Task's output model instead of --ssl_checkpoint",
    )
    ap.add_argument(
        '--freeze_esp_encoder',
        action='store_true',
        help='linear-probe the structural branch: freeze it, only train the ESM2 projector + head',
    )
    ap.add_argument(
        '--n-channels',
        type=int,
        nargs='+',
        default=[4, 8, 16, 32],
        help='ESP branch (ResNet3DModule) channel widths - MUST match --ssl_checkpoint. '
        'Auto-overridden when --clearml-ssl-checkpoint carries an encoder_arch artifact.',
    )
    ap.add_argument(
        '--n-blocks',
        type=int,
        nargs='+',
        default=[2, 2, 2, 2],
        help='ESP branch (ResNet3DModule) residual-block count per stage - MUST match --ssl_checkpoint.',
    )
    ap.add_argument(
        '--attention',
        action='store_true',
        help='use AttnResNet3DModule (one self-attention bottleneck block) for the ESP branch '
        'instead of ResNet3DModule - MUST match --ssl_checkpoint. Auto-overridden when '
        '--clearml-ssl-checkpoint carries an encoder_arch artifact.',
    )
    ap.add_argument('--esm-proj-dim', type=int, default=64, help='ESM2 embedding projection width before fusion')
    ap.add_argument('--hidden-dim', type=int, default=64, help='fusion head hidden width')
    ap.add_argument(
        '--dropout',
        type=float,
        default=0.3,
        help='dropout in the ESP branch, ESM2 projector and fusion head - higher than the 0.1 '
        'used elsewhere in the project since n=56 makes overfitting the main risk here.',
    )
    ap.add_argument('--output_dir', type=Path, default=root / 'runs' / 'fusion_cv_lineage')
    ap.add_argument('--n_aug', type=int, default=3)
    ap.add_argument('--max_epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument(
        '--weight_decay',
        type=float,
        default=1e-4,
        help='higher than the 1e-5 used elsewhere in the project, same rationale as --dropout',
    )
    ap.add_argument('--accelerator', type=str, default='auto')
    ap.add_argument('--seed', type=int, default=42)
    add_clearml_args(ap)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    task = init_task(args.clearml_project, args.clearml_task_name or args.output_dir.name, args.clearml_tags)
    if args.clearml_dataset:
        args.cache_root = Path(resolve_data_dirs([], args.clearml_dataset)[0])
    if args.clearml_esm_dataset:
        args.esm_embeddings = Path(resolve_data_dirs([], [args.clearml_esm_dataset])[0]) / 'embeddings.pt'
    args.ssl_checkpoint = resolve_ssl_checkpoint(args.ssl_checkpoint, args.clearml_ssl_checkpoint)
    arch = resolve_ssl_architecture(args.clearml_ssl_checkpoint)
    if arch is not None:
        args.n_channels, args.n_blocks = arch['n_channels'], arch['n_blocks']
        args.attention = arch.get('attention', args.attention)
        print(
            f"ESP branch architecture from ClearML task: n_channels={args.n_channels} "
            f"n_blocks={args.n_blocks} attention={args.attention}"
        )
    # Connect only after cache_root/esm_embeddings/ssl_checkpoint/n_channels/n_blocks are resolved
    # to their final values - see the same fix applied to finetune_ssl_resnet.py/pretrain.py.
    if task is not None:
        task.connect(vars(args))

    device = 'cuda' if (args.accelerator in ('auto', 'gpu') and torch.cuda.is_available()) else 'cpu'
    print(f'Device: {device}')
    if args.ssl_checkpoint:
        print(f'ESP branch SSL checkpoint: {args.ssl_checkpoint} (freeze_esp_encoder={args.freeze_esp_encoder})')
    else:
        print('No SSL checkpoint given - ESP branch trains from scratch')

    df = pd.read_csv(args.dataset_csv).drop_duplicates('Entity')
    target_map = dict(zip(df['Entity'], df['Viscosity_at_150'].astype(float)))
    fold_df = pd.read_csv(args.cv_folds)
    cache_idx = index_cache(args.cache_root)

    missing = [e for e in fold_df['Entity'] if e not in cache_idx]
    if missing:
        print(f'WARNING: dropping {len(missing)} entities with no cached ESP tensors: {missing}')
        fold_df = fold_df[~fold_df['Entity'].isin(missing)].reset_index(drop=True)

    esm_features = build_esm_features(fold_df['Entity'].tolist(), args.esm_embeddings, args.structures_dir)

    folds = sorted(fold_df['fold'].unique())
    oof = {}
    fold_val_loss = {}

    for fold in folds:
        L.seed_everything(args.seed, workers=True)
        train_ents = fold_df[fold_df['fold'] != fold]['Entity'].tolist()
        val_ents = fold_df[fold_df['fold'] == fold]['Entity'].tolist()

        Xtr_esp, Xtr_esm, ytr_raw, sid_tr = build_tensors(train_ents, target_map, cache_idx, esm_features, args.n_aug)
        Xva_esp, Xva_esm, yva_raw, sid_va = build_tensors(val_ents, target_map, cache_idx, esm_features, args.n_aug)

        # Standardize the target on TRAIN statistics only - see run_cv_resnet.py for why.
        mu = float(ytr_raw.mean())
        sd = float(ytr_raw.std(unbiased=False)) or 1.0
        ytr = (ytr_raw - mu) / sd
        yva = (yva_raw - mu) / sd

        train_loader = DataLoader(
            FusionDataset(Xtr_esp, Xtr_esm, ytr),
            batch_size=args.batch_size,
            sampler=QuanSampler(sid_tr, batch_size=args.batch_size),
            num_workers=0,
        )
        val_loader = DataLoader(FusionDataset(Xva_esp, Xva_esm, yva), batch_size=args.batch_size, num_workers=0)

        model = FusionModel(
            n_channels=args.n_channels,
            n_blocks=args.n_blocks,
            esm_dim=ESM2_H_L_DIM,
            esm_proj_dim=args.esm_proj_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            attention=args.attention,
        )
        if args.ssl_checkpoint:
            state_dict = torch.load(args.ssl_checkpoint, map_location='cpu')
            model.esp_encoder.load_state_dict(state_dict, strict=True)
        if args.freeze_esp_encoder:
            model.freeze_esp_encoder()

        lit = FusionLitModel(model=model, lr=args.lr, weight_decay=args.weight_decay)
        trainer = L.Trainer(
            max_epochs=args.max_epochs,
            accelerator=args.accelerator,
            callbacks=[
                EarlyStopping(monitor='val_loss', patience=args.patience, mode='min'),
                ClearMLMetricsLogger(task, series=f'fold_{fold}'),
            ],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            deterministic=True,
        )
        trainer.fit(lit, train_loader, val_loader)
        fold_val_loss[int(fold)] = float(trainer.callback_metrics.get('val_loss', float('nan')))

        val_preds = predict_per_entity(model, Xva_esp, Xva_esm, sid_va, args.batch_size, device) * sd + mu
        for ent, p in zip(val_ents, val_preds):
            oof[ent] = float(p)
        print(f'fold {fold}: {len(val_ents)} val entities, val_loss={fold_val_loss[int(fold)]:.3f}')

    entities = fold_df['Entity'].tolist()
    y_true = np.array([target_map[e] for e in entities])
    y_pred = np.array([oof[e] for e in entities])

    metrics = {
        'spearman': float(spearmanr(y_true, y_pred).correlation),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred)),
        'model_arch': 'fusion_attn' if args.attention else 'fusion',
        'n_channels': args.n_channels,
        'n_blocks': args.n_blocks,
        'esm_proj_dim': args.esm_proj_dim,
        'hidden_dim': args.hidden_dim,
        'ssl_checkpoint': str(args.ssl_checkpoint) if args.ssl_checkpoint else None,
        'freeze_esp_encoder': bool(args.freeze_esp_encoder),
        'cv': 'lineage_folds',
        'n_splits': len(folds),
        'n_samples': len(entities),
        'n_aug': args.n_aug,
        'max_epochs': args.max_epochs,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'dropout': args.dropout,
        'batch_size': args.batch_size,
        'target_standardized': True,
        'fold_val_loss': fold_val_loss,
    }
    predictions_path = args.output_dir / 'predictions.csv'
    metrics_path = args.output_dir / 'metrics.json'
    pd.DataFrame(
        {
            'Entity': entities,
            'lineage': [fold_df.set_index('Entity').loc[e, 'lineage'] for e in entities],
            'fold': [int(fold_df.set_index('Entity').loc[e, 'fold']) for e in entities],
            'Viscosity_at_150': y_true,
            'predicted': y_pred,
        }
    ).to_csv(predictions_path, index=False)
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(
        f"\nFusion (ESP + ESM2, lineage CV): Spearman={metrics['spearman']:.4f}  "
        f"MAE={metrics['mae']:.3f}  R2={metrics['r2']:.4f}"
    )
    print(f'Saved to {args.output_dir}')

    if task is not None:
        logger = task.get_logger()
        for key in ('spearman', 'mae', 'r2'):
            logger.report_single_value(name=key, value=metrics[key])
        task.upload_artifact(name='predictions', artifact_object=str(predictions_path))
        task.upload_artifact(name='metrics', artifact_object=str(metrics_path))
        task.close()


if __name__ == '__main__':
    main()
