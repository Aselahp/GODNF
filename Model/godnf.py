"""Core GODNF layer from Graph Neural Diffusion via Generalized Opinion Dynamics."""

import torch
from torch import nn
from torch.nn import functional as F


def segment_sparsemax(scores, row, num_nodes):
    """Project the edge scores of each receiving node onto a simplex."""
    if scores.numel() == 0:
        return scores

    by_score = scores.argsort(descending=True)
    order = by_score[row[by_score].argsort(stable=True)]
    values, group = scores[order], row[order]
    counts = torch.bincount(group, minlength=num_nodes)
    starts = counts.cumsum(0) - counts

    ranks = torch.arange(values.numel(), device=row.device) - starts[group] + 1
    prefix = F.pad(values.cumsum(0), (1, 0))
    cumulative = prefix[1:] - prefix[starts[group]]
    support = 1 + ranks * values > cumulative
    size = torch.zeros_like(counts).index_add(0, group, support.long()).clamp_min(1)
    last = (starts + size - 1).clamp_max(values.numel() - 1)
    threshold = (cumulative[last] - 1) / size
    weights = (values - threshold[group]).clamp_min(0)
    return torch.empty_like(weights).scatter(0, order, weights)


class GODNF(nn.Module):

    def __init__(self, in_features, hidden_features, num_nodes, edge_index,
                 alpha=0.3, init_mu=0.8, steps=2, learn_mu=True,
                 use_static_weights=True):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 3 * hidden_features),
            nn.ReLU(),
            nn.Linear(3 * hidden_features, hidden_features),
        )
        for layer in (self.encoder[0], self.encoder[2]):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.register_buffer("edge_index", edge_index.clone())
        self.anchor_logits = nn.Parameter(torch.rand(num_nodes))
        self.edge_scores = nn.Parameter(0.1 * torch.rand(edge_index.size(1)) + 0.01)
        raw_mu = torch.tensor(float(init_mu)).clamp_min(1e-4).expm1().log()
        if learn_mu:
            self.raw_mu = nn.Parameter(raw_mu)
        else:
            self.register_buffer("raw_mu", raw_mu)
        self.alpha = alpha
        self.steps = steps
        self.use_static_weights = use_static_weights
        self._score_leaves = []
        if not use_static_weights:
            self.register_buffer("delta_cache", torch.zeros(max(steps - 1, 0),
                                                            edge_index.size(1)))

    @torch.no_grad()
    def cache_gradients(self):
        """Cache the dynamic score gradients from the latest backward pass."""
        if self.use_static_weights:
            return
        scores_by_step = [self.edge_scores, *self._score_leaves]
        for cached, scores in zip(self.delta_cache, scores_by_step):
            if scores.grad is not None:
                cached.copy_(scores.grad)

    def forward(self, x):
        row, col = self.edge_index
        num_nodes = self.anchor_logits.numel()
        h0 = h = self.encoder(x)
        self._score_leaves = []
        stability_penalty = h.new_zeros(())
        if self.steps == 0:
            return h, stability_penalty

        anchor = self.anchor_logits.sigmoid()
        # Trailing singleton dimensions broadcast over features and any batch.
        expand = (-1,) + (1,) * (h.dim() - 1)
        node_anchor = anchor.view(expand)
        mu = F.softplus(self.raw_mu)

        degree = torch.bincount(row, minlength=num_nodes).to(h.dtype)
        inv_sqrt_degree = degree.clamp_min(1).rsqrt() * (degree > 0)
        normalized = inv_sqrt_degree[row] * inv_sqrt_degree[col]

        scores = self.edge_scores
        for step in range(self.steps):
            if step > 0 and not self.use_static_weights:
                # Reference update uses eta(step - 1) = 1 / step.
                scores = scores.detach() + (1.0 / step) * self.delta_cache[step - 1]
                if self.training and torch.is_grad_enabled():
                    scores.requires_grad_(True)
                    self._score_leaves.append(scores)

            if step == 0 or not self.use_static_weights:
                weights = segment_sparsemax(scores, row, num_nodes)
                # L = I - D^(-1/2) A D^(-1/2). Combine W h and -mu * L h.
                edge_coeff = weights + mu * normalized

                # The original bound sums absolute terms from W and -mu * L
                # separately and counts the penalty once for static weights.
                diagonal = (1 - anchor) * mu
                off_diagonal = (1 - anchor[row]) * edge_coeff
                row_bound = diagonal.index_add(0, row, off_diagonal).max()
                col_bound = diagonal.index_add(0, col, off_diagonal).max()
                stability_penalty = stability_penalty + (
                    (row_bound * col_bound).sqrt() - 1
                ).relu()

            messages = edge_coeff.view(expand) * h[col]
            influence = torch.zeros_like(h).index_add(0, row, messages) - mu * h
            h = self.alpha * h + (1 - self.alpha) * (
                node_anchor * h0 + (1 - node_anchor) * influence
            )
        return h, stability_penalty
