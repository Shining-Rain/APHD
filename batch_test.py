import numpy as np
import torch

from data import DataLoader


def fix_random_seed(seed: int) -> None:
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def iter_minibatch(tensor, batch_size: int = 1024):
    for i in range(0, len(tensor), batch_size):
        yield tensor[i : i + batch_size]


def evaluate_allranking(dataset: DataLoader, model, device, Ks, batch_size_eval: int):
    model.eval()
    users = list(dataset.test_dict)
    if not users:
        raise ValueError("Ranking evaluation requires at least one held-out user.")
    results = {name: np.zeros(len(Ks)) for name in ("precision", "recall", "ndcg")}
    max_k = max(Ks)

    with torch.no_grad():
        for batch_users in iter_minibatch(users, batch_size=batch_size_eval):
            exclude_users, exclude_items = [], []
            all_positive = dataset.get_user_pos_items(batch_users)
            ground_true = [dataset.test_dict[u] for u in batch_users]

            batch_users_device = torch.as_tensor(batch_users, dtype=torch.long, device=device)
            rating = model.evaluation_scores(batch_users_device)
            for i, items in enumerate(all_positive):
                exclude_users.extend([i] * len(items))
                exclude_items.extend(items)
            rating[exclude_users, exclude_items] = -1e9
            top_items = torch.topk(rating, k=max_k).indices.cpu()
            del rating

            batch_metrics = eval_one_batch((top_items, ground_true), Ks)
            for name in results:
                results[name] += batch_metrics[name]

    for name in results:
        results[name] /= len(users)
    return results


def eval_one_batch(enum_item, cutoffs=(10, 20, 30, 50, 100)):
    recommender_items = enum_item[0].numpy()
    ground_truth_items = enum_item[1]
    r = build_label(ground_truth_items, recommender_items)
    precision, recall, ndcg = [], [], []
    for k in cutoffs:
        recall.append(recall_at_k(r, k, ground_truth_items))
        precision.append(precision_at_k(r, k))
        ndcg.append(ndcg_at_k(r, k, ground_truth_items))
    return {
        "recall": np.array(recall),
        "precision": np.array(precision),
        "ndcg": np.array(ndcg),
    }


def ndcg_at_k(r, k, test_data):
    prediction_data = r[:, :k]
    test_matrix = np.zeros((len(prediction_data), k))
    for i, items in enumerate(test_data):
        length = k if k <= len(items) else len(items)
        test_matrix[i, :length] = 1
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = np.sum(test_matrix * discount, axis=1)
    dcg = np.sum(prediction_data * discount, axis=1)
    idcg[idcg == 0.0] = 1.0
    ndcg = dcg / idcg
    ndcg[np.isnan(ndcg)] = 0.0
    return np.sum(ndcg)


def recall_at_k(r, k, test_data):
    right_prediction = r[:, :k].sum(1)
    recall_num = np.array([len(items) for items in test_data])
    return np.sum(right_prediction / recall_num)


def precision_at_k(r, k):
    return np.sum(r[:, :k].sum(1)) / k


def build_label(true_data, pred_data):
    rows = []
    for ground_true, pred_top_k in zip(true_data, pred_data):
        target_set = set(ground_true)
        rows.append(np.array([1.0 if item in target_set else 0.0 for item in pred_top_k], dtype=np.float64))
    return np.array(rows, dtype=np.float64)
