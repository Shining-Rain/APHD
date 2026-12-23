import argparse
import math
import os
import time
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import torch.optim as optim

import batch_test
import data as d
from APHD import APHD


DATASETS = ("douban-book", "douban-movie", "yelp")
MAX_EPOCHS = {
    "douban-book": 1000,
    "douban-movie": 3600,
    "yelp": 340,
}
MONITOR_INTERVAL = {
    "douban-book": 20,
    "douban-movie": 25,
    "yelp": 10,
}
MONITOR_PATIENCE = {
    "douban-book": 15,
    "douban-movie": 24,
    "yelp": 6,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS + ("all",), default="douban-book")
    parser.add_argument("--path", default="./Data/")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--monitor_interval", type=int, default=None)
    parser.add_argument("--monitor_patience", type=int, default=None)
    parser.add_argument("--monitor_min_epochs", type=int, default=0)
    return parser.parse_args()


def model_config(dataset):
    is_yelp = dataset == "yelp"
    return SimpleNamespace(
        dataset=dataset,
        learning_rate=0.005,
        eaf_lr={"douban-book": 0.0005, "douban-movie": 0.0008, "yelp": 0.001}[dataset],
        eta_min_ratio=0.03,
        latent_dim=140,
        weight_decay=0.0,
        batch_size=1024,
        dropout={"douban-book": 0.50, "douban-movie": 0.45, "yelp": 0.40}[dataset],
        decoder_temperature={"douban-book": 0.09, "douban-movie": 0.18, "yelp": 0.16}[dataset],
        grad_clip=5.0 if dataset == "douban-book" else 0.0,
        interaction_kl_weight=1e-3,
        high_pass_compensation=0.2,
        num_social_prototypes=10,
        social_geometry_weight=0.01 if is_yelp else 0.1,
        prototype_update_coefficient=0.1,
        alignment_weight=2e-3,
        renyi_order=0.3,
        row_mass_scale=0.1,
        kde_temperature=2.0,
        matched_affinity_weight=1.4,
        social_kl_weight=0.003 if is_yelp else 0.1,
        gate_temperature=2.5,
        uncertainty_calibration_weight=0.1,
        social_residual_weight=0.16,
        objective_agreement_scale=2.0,
    )


def normalize_rows(matrix):
    matrix = matrix.tocsr().astype(np.float32)
    row_sum = np.asarray(matrix.sum(axis=1)).reshape(-1)
    inverse = np.zeros_like(row_sum, dtype=np.float32)
    np.divide(1.0, row_sum, out=inverse, where=row_sum > 0)
    return sp.diags(inverse).dot(matrix).tocsr()


def structural_support(matrix, device):
    degree = np.asarray(matrix.sum(axis=1)).reshape(-1)
    log_degree = np.log1p(degree)
    support = log_degree / (log_degree.max() + 1e-8)
    return torch.from_numpy(support).float().to(device)


def weight_social_edges_by_support(matrix):
    matrix = matrix.tocoo().astype(np.float32)
    incoming = np.asarray(sp.csr_matrix(matrix).sum(axis=0)).reshape(-1).astype(np.float32)
    mean_incoming = max(float(incoming.mean()), 1e-8)
    weights = np.power(1.0 + incoming[matrix.col] / mean_incoming, -0.5).astype(np.float32)
    return sp.csr_matrix((weights, (matrix.row, matrix.col)), shape=matrix.shape, dtype=np.float32)


def build_neighborhood_target_adjacency(social_matrix):
    adjacency = social_matrix.tocsr().astype(np.float32, copy=True)
    adjacency.sum_duplicates()
    adjacency.eliminate_zeros()
    adjacency.data.fill(1.0)
    valid = np.diff(adjacency.indptr) > 0
    return adjacency, valid


def social_regression_objective(prediction, target, valid):
    if not torch.any(valid):
        return prediction.sum() * 0.0
    return F.mse_loss(prediction[valid], target[valid])


def compute_objective_mismatch(train_matrix, social_target):
    train_matrix = train_matrix.tocsr().astype(np.float32)
    dot = np.asarray(train_matrix.multiply(social_target).sum(axis=1)).reshape(-1)
    train_norm = np.sqrt(np.asarray(train_matrix.multiply(train_matrix).sum(axis=1)).reshape(-1))
    target_norm = np.sqrt(np.asarray(social_target.multiply(social_target).sum(axis=1)).reshape(-1))
    denominator = train_norm * target_norm
    cosine = np.zeros_like(dot, dtype=np.float32)
    np.divide(dot, denominator + 1e-8, out=cosine, where=denominator > 0)
    mismatch = 1.0 - np.clip(cosine, 0.0, 1.0)
    mismatch[train_norm == 0] = 1.0
    mismatch[target_norm == 0] = 1.0
    return mismatch.astype(np.float32)


def prepare_stage(dataset, path, seed, max_epochs, *, refit=True):
    batch_test.fix_random_seed(seed)
    loader = d.DataLoader(os.path.join(path, dataset), include_validation=refit)
    target_social_data, target_valid = build_neighborhood_target_adjacency(loader.social_data)
    loader.social_data = weight_social_edges_by_support(loader.social_data)
    loader.social_graph = normalize_rows(loader.social_data)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = loader.train_data.tocsr().astype(np.float32)
    users_num, items_num = train_data.shape
    config = model_config(dataset)

    social_target_matrix = normalize_rows(target_social_data).dot(train_data).tocsr().astype(np.float32)
    loader.interaction_structural_support = structural_support(train_data, device)
    loader.social_structural_support = structural_support(loader.social_data, device)
    loader.objective_mismatch = torch.from_numpy(
        compute_objective_mismatch(train_data, social_target_matrix)
    ).float().to(device)

    model = APHD(
        items_num=items_num,
        dataset=loader,
        device=device,
        args=config,
        dropout=config.dropout,
    ).to(device)

    backbone, fusion = [], []
    for key, param in model.named_parameters():
        group = fusion if key.startswith(("eaf.", "structural_support_encoder.")) else backbone
        group.append(param)
    optimizer = optim.Adam(
        [{"params": backbone, "lr": config.learning_rate}, {"params": fusion, "lr": config.eaf_lr}],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    def cosine_factor(completed):
        step = min(completed, max_epochs)
        return config.eta_min_ratio + 0.5 * (1.0 - config.eta_min_ratio) * (
            1.0 + math.cos(math.pi * step / max(max_epochs, 1))
        )

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_factor)
    rng_gen = torch.Generator(device=device).manual_seed(seed)
    all_labels = torch.from_numpy(train_data.toarray() > 0).contiguous()
    all_social_targets = torch.from_numpy(social_target_matrix.toarray()).contiguous()

    return SimpleNamespace(
        loader=loader,
        device=device,
        all_labels=all_labels,
        all_social_targets=all_social_targets,
        target_valid=torch.from_numpy(target_valid).to(device),
        users_num=users_num,
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        rng_gen=rng_gen,
    )


def train_epoch(stage):
    stage.model.train()
    objective_sum = 0.0
    batch_count = 0
    started = time.time()
    order = torch.randperm(stage.users_num, device=stage.device, generator=stage.rng_gen)
    order_cpu = order.cpu()

    for start in range(0, stage.users_num, stage.config.batch_size):
        end = min(start + stage.config.batch_size, stage.users_num)
        users = order[start:end]
        users_cpu = order_cpu[start:end]
        labels = stage.all_labels[users_cpu].to(stage.device).float()
        social_target = stage.all_social_targets[users_cpu].to(stage.device)

        stage.optimizer.zero_grad()
        (
            interaction_logits,
            social_regression,
            interaction_mu,
            interaction_logvar,
            social_mu,
            social_logvar,
            interaction_latent,
            social_latent,
        ) = stage.model(users)

        interaction_loss = stage.model.interaction_preference_objective(
            interaction_logits,
            labels,
            interaction_mu,
            interaction_logvar,
            stage.config.interaction_kl_weight,
        )
        social_regression_loss = social_regression_objective(
            social_regression,
            social_target,
            stage.target_valid[users],
        )
        bounded_social_logvar = torch.clamp(social_logvar, min=-10.0, max=10.0)
        social_kl = -0.5 * torch.mean(
            torch.sum(1.0 + bounded_social_logvar - social_mu.pow(2) - bounded_social_logvar.exp(), dim=1)
        )
        geometry_loss = stage.model.social_geometry_regularizer(social_latent)
        alignment_loss = stage.model.renyi_overlap_objective(interaction_latent, social_latent)
        loss = (
            interaction_loss
            + social_regression_loss
            + stage.config.social_kl_weight * social_kl
            + stage.config.social_geometry_weight * geometry_loss
            + stage.config.alignment_weight * alignment_loss
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite APHD objective")
        loss.backward()
        if stage.config.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(stage.model.parameters(), max_norm=stage.config.grad_clip)
        stage.optimizer.step()
        objective_sum += float(loss.item())
        batch_count += 1

    stage.scheduler.step()
    return objective_sum / max(batch_count, 1), time.time() - started


def evaluate(stage, evaluation_dict):
    original_dict = stage.loader.test_dict
    stage.loader.test_dict = evaluation_dict
    try:
        return batch_test.evaluate_allranking(
            stage.loader,
            stage.model,
            stage.device,
            [10, 20, 30, 50, 100],
            stage.config.batch_size,
        )
    finally:
        stage.loader.test_dict = original_dict


def select_epoch(dataset, path, seed, max_epochs, monitor_interval, monitor_patience, monitor_min_epochs):
    stage = prepare_stage(dataset, path, seed, max_epochs, refit=False)
    validation_dict = stage.loader.load_eval_dict("val.txt")
    best_epoch = 0
    best_score = -float("inf")
    best_recall = -float("inf")
    best_ndcg = -float("inf")
    bad_checks = 0
    print(f"[Selection] dataset={dataset} users={stage.users_num} batch={stage.config.batch_size} max_epochs={max_epochs}")
    for epoch in range(1, max_epochs + 1):
        objective, epoch_time = train_epoch(stage)
        if epoch == 1 or epoch % 100 == 0:
            print(f"[Selection {epoch:04d}/{max_epochs:04d}] objective={objective:.6f} time={epoch_time:.2f}s")
        if epoch % max(monitor_interval, 1) != 0 and epoch != max_epochs:
            continue
        result = evaluate(stage, validation_dict)
        recall20 = float(result["recall"][1])
        ndcg20 = float(result["ndcg"][1])
        score = (recall20 * ndcg20) ** 0.5
        print(f"[Validation {epoch:04d}] R@20={recall20:.6f} N@20={ndcg20:.6f}")
        if score > best_score:
            best_score = score
            best_recall = recall20
            best_ndcg = ndcg20
            best_epoch = epoch
            bad_checks = 0
        else:
            bad_checks += 1
        if epoch >= monitor_min_epochs and bad_checks >= monitor_patience:
            break
    if best_epoch <= 0:
        raise RuntimeError("Validation did not produce a selected epoch.")
    print(f"[Selection complete] dataset={dataset} best_epoch={best_epoch} best_R@20={best_recall:.6f} best_N@20={best_ndcg:.6f}")
    del stage
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_epoch


def refit_and_test(dataset, path, seed, selected_epoch, max_epochs):
    stage = prepare_stage(dataset, path, seed, max_epochs, refit=True)
    print(f"[Refit] dataset={dataset} users={stage.users_num} batch={stage.config.batch_size} epochs={selected_epoch}")
    for epoch in range(1, selected_epoch + 1):
        objective, epoch_time = train_epoch(stage)
        if epoch == 1 or epoch % 100 == 0 or epoch == selected_epoch:
            print(f"[Refit {epoch:04d}/{selected_epoch:04d}] objective={objective:.6f} time={epoch_time:.2f}s")
    result = evaluate(stage, stage.loader.test_dict)
    print(f"[Test once] dataset={dataset}")
    for index, cutoff in enumerate((10, 20, 30, 50, 100)):
        print(f"@{cutoff}: Recall={result['recall'][index]:.5f} NDCG={result['ndcg'][index]:.5f}")
    del stage
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def run_dataset(dataset, cli_args):
    max_epochs = cli_args.max_epochs if cli_args.max_epochs is not None else MAX_EPOCHS[dataset]
    monitor_interval = cli_args.monitor_interval if cli_args.monitor_interval is not None else MONITOR_INTERVAL[dataset]
    monitor_patience = cli_args.monitor_patience if cli_args.monitor_patience is not None else MONITOR_PATIENCE[dataset]
    selected_epoch = select_epoch(
        dataset,
        cli_args.path,
        cli_args.seed,
        max_epochs,
        monitor_interval,
        monitor_patience,
        cli_args.monitor_min_epochs,
    )
    return refit_and_test(dataset, cli_args.path, cli_args.seed, selected_epoch, max_epochs)


def main():
    cli_args = parse_args()
    datasets = DATASETS if cli_args.dataset == "all" else (cli_args.dataset,)
    results = {}
    for dataset in datasets:
        results[dataset] = run_dataset(dataset, cli_args)
    return results


if __name__ == "__main__":
    main()
