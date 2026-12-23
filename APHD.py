import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GSMGraphEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim, dropout, high_pass_compensation):
        super().__init__()
        self.projection = nn.Linear(input_dim, latent_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.lambda_s = high_pass_compensation
        self._topo_t = None

    def forward(self, topology_matrix):
        if self._topo_t is None or self._topo_t.device != topology_matrix.device:
            self._topo_t = topology_matrix.transpose(0, 1).coalesce()
        h = torch.sparse.mm(topology_matrix, self.projection.weight.t()) + self.projection.bias
        item_state = torch.sparse.mm(self._topo_t, h)
        h_smooth = torch.sparse.mm(topology_matrix, item_state)
        h = self.dropout(h + self.lambda_s * (h - h_smooth))
        return h.chunk(2, dim=1)


class GSMSocialEncoder(nn.Module):
    def __init__(self, num_users, latent_dim, dropout):
        super().__init__()
        self.posterior_projection = nn.Linear(num_users, latent_dim * 2)
        self.state_dropout = nn.Dropout(dropout)

    def forward(self, social_topology, user_ids):
        posterior_params = torch.sparse.mm(
            social_topology,
            self.posterior_projection.weight.t(),
        ) + self.posterior_projection.bias
        posterior_params = self.state_dropout(posterior_params[user_ids])
        return posterior_params.chunk(2, dim=1)


class EvidenceAwareAdaptiveFusion(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, slope=0.1):
        super().__init__()
        self.reliability_estimator = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=slope),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        interaction_latent,
        social_latent,
        interaction_evidence,
        social_evidence,
        extra_evidence,
        temperature=2.5,
    ):
        joint_state = torch.cat(
            (interaction_latent, social_latent, interaction_evidence, social_evidence, extra_evidence),
            dim=1,
        )
        energy = self.reliability_estimator(joint_state)
        t = float(temperature) if float(temperature) > 1e-8 else 1.0
        return torch.sigmoid(energy / t)


class StructuralSupportEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.projection = nn.Linear(1, latent_dim)

    def forward(self, scalar_evidence):
        return F.normalize(torch.tanh(self.projection(scalar_evidence)), p=2, dim=1)


class APHD(nn.Module):
    def __init__(self, items_num, dataset, device, args, dropout=0.0):
        super().__init__()
        self.device = device
        self.dataset = dataset
        self.args = args
        self.latent_dim = args.latent_dim
        self.items_num = items_num

        self.interaction_encoder = GSMGraphEncoder(
            items_num,
            self.latent_dim,
            dropout=dropout,
            high_pass_compensation=args.high_pass_compensation,
        )
        self.social_encoder = GSMSocialEncoder(
            num_users=dataset.num_users,
            latent_dim=self.latent_dim,
            dropout=dropout,
        )
        self.social_prototypes = nn.Parameter(torch.empty(args.num_social_prototypes, self.latent_dim))
        nn.init.xavier_uniform_(self.social_prototypes)

        self.eaf = EvidenceAwareAdaptiveFusion(
            input_dim=self.latent_dim * 4 + 2,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim,
        )
        self.interaction_decoder = nn.Linear(self.latent_dim, items_num)
        self.social_decoder = nn.Linear(self.latent_dim, items_num)
        self.structural_support_encoder = StructuralSupportEncoder(self.latent_dim)
        self.interaction_topology = self._to_sparse_tensor(self.dataset.bipartite_graph).coalesce().to(self.device)
        self.social_topology = self._to_sparse_tensor(self.dataset.social_graph).coalesce().to(self.device)

    def _to_sparse_tensor(self, sp_mat):
        coo = sp_mat.tocoo().astype(np.float32)
        idx = torch.stack([torch.LongTensor(coo.row), torch.LongTensor(coo.col)])
        val = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(idx, val, size=coo.shape)

    def sample_posterior(self, mu, logvar):
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu

    def decode_interaction(self, z):
        zn = F.normalize(z, p=2, dim=1)
        wn = F.normalize(self.interaction_decoder.weight, p=2, dim=1)
        return F.linear(zn, wn, self.interaction_decoder.bias) / float(self.args.decoder_temperature)

    def posterior_uncertainty(self, logvar, user_ids=None):
        batch_logvar = logvar if user_ids is None else logvar[user_ids]
        log_mean = torch.logsumexp(batch_logvar, dim=1, keepdim=True) - math.log(batch_logvar.shape[1])
        return torch.logaddexp(torch.zeros_like(log_mean), log_mean)

    def interaction_preference_objective(self, recon_x, target, mu, logvar, beta=1.0):
        log_prob = F.log_softmax(recon_x, dim=1)
        ll = -torch.mean(torch.sum(log_prob * target, dim=-1))
        bounded_logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        kld = -0.5 * torch.mean(
            torch.sum(1.0 + bounded_logvar - mu.pow(2) - bounded_logvar.exp(), dim=1)
        )
        return ll + beta * kld

    def social_geometry_regularizer(self, z):
        dist = (z.unsqueeze(1) - self.social_prototypes.unsqueeze(0)).pow(2).sum(dim=2)
        assigned = self.social_prototypes[dist.argmin(dim=1)]
        latent_pull = (z - assigned.detach()).pow(2).sum(dim=1)
        prototype_update = (z.detach() - assigned).pow(2).sum(dim=1)
        return (latent_pull + float(self.args.prototype_update_coefficient) * prototype_update).mean()

    def renyi_overlap_objective(self, interaction_latent, social_latent):
        norm_i = F.normalize(interaction_latent, p=2, dim=1)
        norm_s = F.normalize(social_latent, p=2, dim=1)
        affinity = torch.exp(torch.mm(norm_i, norm_s.t()) / self.args.kde_temperature)
        diag = affinity.diag()
        matched = diag * self.args.matched_affinity_weight
        row_mass = matched + (affinity.sum(dim=1) - diag)
        q = self.args.renyi_order
        return (-matched.pow(q).div(q) + (self.args.row_mass_scale * row_mass).pow(q).div(q)).mean()

    def representation_mismatch(self, interaction_latent, social_latent):
        temperature = self.args.kde_temperature
        cosine = F.cosine_similarity(interaction_latent, social_latent, dim=1, eps=1e-12)
        affinity = torch.exp((cosine.clamp(-1.0, 1.0) - 1.0) / temperature)
        relative = affinity / (1.0 + 1e-8 * math.exp(-1.0 / temperature))
        return (1.0 - relative.clamp(0.0, 1.0)).unsqueeze(1)

    def eaf_mismatch_context(self, interaction_latent, social_latent, batch_idx):
        representation = self.representation_mismatch(interaction_latent, social_latent)
        objective = self.dataset.objective_mismatch[batch_idx].unsqueeze(1)
        return torch.cat((representation, objective), dim=1)

    def objective_aware_social_residual(self, interaction_logits, social_regression, interaction_gate, batch_idx):
        social_score = social_regression.detach()
        social_score = (social_score - social_score.mean(dim=1, keepdim=True)) / (
            social_score.std(dim=1, keepdim=True, unbiased=False) + 1e-8
        )
        objective_mismatch = self.dataset.objective_mismatch[batch_idx].unsqueeze(1).to(interaction_logits.device)
        agreement = torch.exp(
            -float(self.args.objective_agreement_scale) * objective_mismatch.detach().clamp_min(0.0)
        )
        social_weight = (1.0 - interaction_gate).mean(dim=1, keepdim=True)
        return interaction_logits + float(self.args.social_residual_weight) * agreement * social_weight * social_score

    def evaluation_scores(self, user_ids):
        return self(user_ids.long())[0]

    def forward(self, user_ids):
        batch_idx = user_ids.long()
        interaction_mu, interaction_logvar = self.interaction_encoder(self.interaction_topology)
        social_mu, social_logvar = self.social_encoder(self.social_topology, batch_idx)
        interaction_latent = self.sample_posterior(interaction_mu, interaction_logvar)[batch_idx]
        social_latent = self.sample_posterior(social_mu, social_logvar)

        uncertainty_gap = self.posterior_uncertainty(social_logvar) - self.posterior_uncertainty(
            interaction_logvar, batch_idx
        )
        evidence_i = self.structural_support_encoder(
            self.dataset.interaction_structural_support[batch_idx].unsqueeze(1)
        )
        evidence_s = self.structural_support_encoder(
            self.dataset.social_structural_support[batch_idx].unsqueeze(1)
        )
        mismatch_context = self.eaf_mismatch_context(interaction_latent, social_latent, batch_idx)
        interaction_gate = self.eaf(
            interaction_latent,
            social_latent,
            evidence_i,
            evidence_s,
            extra_evidence=mismatch_context,
            temperature=self.args.gate_temperature,
        )
        bounded_delta = torch.tanh(uncertainty_gap).expand_as(interaction_gate)
        interaction_gate = torch.clamp(
            interaction_gate
            + float(self.args.uncertainty_calibration_weight)
            * interaction_gate
            * (1.0 - interaction_gate)
            * bounded_delta,
            min=0.0,
            max=1.0,
        )
        fused_representation = interaction_gate * interaction_latent + (1.0 - interaction_gate) * social_latent
        interaction_logits = self.decode_interaction(fused_representation)
        social_regression = self.social_decoder(social_latent)
        scores = self.objective_aware_social_residual(
            interaction_logits, social_regression, interaction_gate, batch_idx
        )
        return (
            scores,
            social_regression,
            interaction_mu,
            interaction_logvar,
            social_mu,
            social_logvar,
            interaction_latent,
            social_latent,
        )
