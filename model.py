#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ------------------------------------------------------------------
# 1. Layer-wise Attention Mixer
# ------------------------------------------------------------------
class AttenMixer(nn.Module):
    """
    Weighted aggregation of multiple layer embeddings.
    Each layer receives a learnable query vector.
    """

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()

        self.query = nn.Parameter(torch.empty(num_layers, hidden_dim))
        nn.init.xavier_uniform_(self.query)

    def forward(self, emb_list: List[torch.Tensor]) -> torch.Tensor:
        stack = torch.stack(emb_list, dim=1)

        score = torch.einsum("bld,ld->bl", stack, self.query)
        alpha = torch.softmax(score, dim=1)

        out = torch.einsum("bld,bl->bd", stack, alpha)

        return out


# ------------------------------------------------------------------
# 2. LightGCL + Atten-Mixer
# ------------------------------------------------------------------
class LightGCL(nn.Module):
    """
    LightGCL variant with SVD propagation and Atten-Mixer aggregation.

    Loss:
    - BPR ranking loss
    - optional in-batch contrastive loss
    - L2 regularisation on base embeddings
    """

    def __init__(
        self,
        n_u,
        n_i,
        d,
        u_mul_s,
        v_mul_s,
        ut,
        vt,
        train_csr,
        adj_norm,
        l,
        temp,
        lambda_1,
        lambda_2,
        dropout,
        batch_user,
        device,
    ):
        super().__init__()

        self.E_u_0 = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(n_u, d))
        )

        self.E_i_0 = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(n_i, d))
        )

        self.train_csr = train_csr
        self.adj_norm = adj_norm

        self.l = l
        self.temp = temp
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.dropout = dropout
        self.batch_user = batch_user
        self.device = device

        self.register_buffer("u_mul_s", u_mul_s)
        self.register_buffer("v_mul_s", v_mul_s)
        self.register_buffer("ut", ut)
        self.register_buffer("vt", vt)

        self.atten_u = AttenMixer(d, l + 1)
        self.atten_i = AttenMixer(d, l + 1)

        self.E_u = None
        self.E_i = None
        self.G_u = None
        self.G_i = None

    # ------------------------------------------------------------------
    # 3. Embedding propagation
    # ------------------------------------------------------------------
    def compute_embeddings(self):
        E_u_list = [self.E_u_0]
        E_i_list = [self.E_i_0]

        G_u_list = [self.E_u_0]
        G_i_list = [self.E_i_0]

        for layer in range(1, self.l + 1):
            vt_ei = self.vt @ E_i_list[layer - 1]
            g_u = self.u_mul_s @ vt_ei

            ut_eu = self.ut @ E_u_list[layer - 1]
            g_i = self.v_mul_s @ ut_eu

            G_u_list.append(g_u)
            G_i_list.append(g_i)

            E_u_list.append(g_u)
            E_i_list.append(g_i)

        G_u = sum(G_u_list)
        G_i = sum(G_i_list)

        E_u = self.atten_u(E_u_list)
        E_i = self.atten_i(E_i_list)

        return E_u, E_i, G_u, G_i

    # ------------------------------------------------------------------
    # 4. Forward
    # ------------------------------------------------------------------
    def forward(self, uids, iids, pos, neg, test=False, topk=20):
        E_u, E_i, G_u, G_i = self.compute_embeddings()

        self.E_u = E_u
        self.E_i = E_i
        self.G_u = G_u
        self.G_i = G_i

        if test:
            scores = E_u[uids] @ E_i.T

            mask = torch.tensor(
                self.train_csr[uids.cpu().numpy()].toarray(),
                device=self.device,
                dtype=torch.float32
            )

            scores = scores * (1 - mask) - 1e8 * mask

            k = min(topk, scores.size(1))
            return torch.topk(scores, k=k, dim=1).indices

        # ---------- BPR loss ----------
        u_emb = E_u[uids]
        pos_emb = E_i[pos]
        neg_emb = E_i[neg]

        pos_scores = (u_emb * pos_emb).sum(dim=-1)
        neg_scores = (u_emb * neg_emb).sum(dim=-1)

        loss_r = -F.logsigmoid(pos_scores - neg_scores).mean()

        # ---------- Optional in-batch contrastive loss ----------
        if self.lambda_1 > 0:
            G_u_norm = F.normalize(G_u, p=2, dim=1)
            E_u_norm = F.normalize(E_u, p=2, dim=1)

            G_i_norm = F.normalize(G_i, p=2, dim=1)
            E_i_norm = F.normalize(E_i, p=2, dim=1)

            user_logits = G_u_norm[uids] @ E_u_norm[uids].T
            user_logits = user_logits / self.temp

            user_labels = torch.arange(
                user_logits.size(0),
                device=self.device
            )

            unique_iids = torch.unique(iids)

            item_logits = G_i_norm[unique_iids] @ E_i_norm[unique_iids].T
            item_logits = item_logits / self.temp

            item_labels = torch.arange(
                item_logits.size(0),
                device=self.device
            )

            loss_s = F.cross_entropy(user_logits, user_labels)
            loss_s = loss_s + F.cross_entropy(item_logits, item_labels)
        else:
            loss_s = torch.tensor(0.0, device=self.device)

        # ---------- L2 regularisation ----------
        loss_reg = self.lambda_2 * (
            self.E_u_0.norm(2).pow(2) + self.E_i_0.norm(2).pow(2)
        )

        loss = loss_r + self.lambda_1 * loss_s + loss_reg

        return loss, loss_r, self.lambda_1 * loss_s
