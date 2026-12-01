"""
Rigid posing of the vertebrae, ribs and sternum of the SKEL skeleton mesh (SKEL v3).

The SKEL spine has only three bones: lumbar_body, thorax and head (plus the pelvis below). With linear blend
skinning (LBS), a vertebra whose vertices are skinned to two of these bones gets bent and sheared, and its
vertices do not move together. In SKEL v3, each vertebra, rib and the sternum is a rigid piece: all its vertices
move with one rigid transformation.

The transformation of a piece interpolates the transformations of the spine bones:
    - Each piece k has constant skinning weights w_k (skel_piece_weights), given by its position along the spine.
      For example L1 follows lumbar_body (1.0), L3 is pelvis 0.4 and lumbar_body 0.6, T7 is lumbar_body 0.5 and
      thorax 0.5, C1 follows the head (1.0). A rib follows its vertebra.
    - The LBS blend of the bone transformations A_k = sum_j w_kj G_j is not a rotation (it shrinks when the bones
      rotate differently). We keep its rotation part R_k (polar decomposition of A_k).
    - The pivot c_k of the piece (its centroid, for a rib its contact with the spine) is placed where the LBS
      blend puts it: R_k c_k + t_k = A_k c_k. So the pieces follow the path of the LBS skeleton and of the skin.

Vertices shared by two pieces (the costal cartilages between the ribs and the sternum) blend the transformations
of these pieces with the weights of skel_piece_binding. The other vertices of the skeleton are posed with LBS
as in SKEL v1.1.1.

Model file keys (SKEL v3, n pieces, Nj bones, Nk skeleton vertices):
    skel_piece_names : n names (sacrum, L5 ... C1, coccyx, rib_1_l ... rib_12_r, sternum)
    skel_piece_weights : n x Nj skinning weights of each piece
    skel_piece_pivot_regressor : n x Nk sparse regressor of the pivot of each piece
    skel_piece_binding : Nk x n sparse, weight of each piece for each vertex (rows of 1, empty if not in a piece)
    skel_piece_mode : 'blend', the method described above
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import coo_matrix


def sparse_tensor(m):
    """ Convert a scipy sparse matrix to a torch sparse tensor"""
    m = coo_matrix(m)
    indices = np.vstack([m.row, m.col])
    return torch.sparse_coo_tensor(indices, m.data, m.shape, dtype=torch.float32).coalesce()


def polar_rotation(M, nb_iter=8):
    """
    Rotation part of the polar decomposition M = R S of matrices close to a rotation.
    params
        M : (..., 3, 3) tensor
        nb_iter : number of Newton iterations, 8 converges to the float precision for the spine blends
    return
        R : (..., 3, 3) tensor of rotations
    """
    # Newton iteration R <- (R + R^-T) / 2, it converges to the closest rotation of M
    R = M
    for _ in range(nb_iter):
        R = 0.5 * (R + torch.linalg.inv(R).transpose(-1, -2))
    return R


class RigidSpine(nn.Module):

    def __init__(self, skel_data):
        super().__init__()

        mode = skel_data.get('skel_piece_mode', 'blend')
        assert mode == 'blend', f"Unsupported skel_piece_mode {mode}, this loader supports 'blend' (SKEL v3)"

        self.piece_names = list(skel_data['skel_piece_names'])

        # Skinning weights of each piece, n x Nj
        self.register_buffer('piece_weights', torch.FloatTensor(np.asarray(skel_data['skel_piece_weights'])))

        # Regressor of the pivot of each piece from the skeleton vertices, n x Nk
        self.register_buffer('pivot_regressor', sparse_tensor(skel_data['skel_piece_pivot_regressor']))

        # Piece weights of the vertices that belong to a piece.
        # We only keep the rows of these vertices: bound_idx (Nb) and binding (Nb x n)
        binding = coo_matrix(skel_data['skel_piece_binding']).tocsr()
        is_bound = binding.getnnz(axis=1) > 0
        self.register_buffer('bound_idx', torch.from_numpy(np.where(is_bound)[0]))
        self.register_buffer('binding', torch.FloatTensor(binding[is_bound].toarray()))

    def piece_transforms(self, G_skel, skel_v_rest):
        """
        Rigid transformation of each piece.
        params
            G_skel : (B, Nj, 4, 4) transformation of each bone from the T pose aligned skeleton to the posed skeleton
            skel_v_rest : (B, Nk, 3) T pose aligned skeleton vertices
        return
            R : (B, n, 3, 3) rotation of each piece
            t : (B, n, 3) translation of each piece
        """
        # LBS blend of the bone transformations for each piece
        A = torch.einsum('kj,bjlm->bklm', self.piece_weights, G_skel) # (B, n, 4, 4)

        # Pivot of each piece in the T pose aligned skeleton
        c = torch.stack([torch.sparse.mm(self.pivot_regressor, v) for v in skel_v_rest]) # (B, n, 3)

        # Rotation: rotation part of the blend
        R = polar_rotation(A[..., :3, :3]) # (B, n, 3, 3)

        # Translation: the pivot goes where the blend puts it, R c + t = A c
        c_blend = torch.matmul(A[..., :3, :3], c.unsqueeze(-1))[..., 0] + A[..., :3, 3] # (B, n, 3)
        t = c_blend - torch.matmul(R, c.unsqueeze(-1))[..., 0] # (B, n, 3)
        return R, t

    def forward(self, skel_v_posed, G_skel, skel_v_align):
        """
        params
            skel_v_posed : (B, Nk, 3) skeleton vertices posed with LBS
            G_skel : (B, Nj, 4, 4) transformation of each bone from the T pose aligned skeleton to the posed skeleton
            skel_v_align : (B, Nk, 4) T pose aligned skeleton vertices, homogeneous coordinates
        return
            skel_v_posed : (B, Nk, 3) same, with the vertices of the pieces posed rigidly
        """
        skel_v_rest = skel_v_align[..., :3]
        R, t = self.piece_transforms(G_skel, skel_v_rest)

        # Transformation of each bound vertex: the one of its piece, or a blend for the vertices shared by two pieces
        Rv = torch.einsum('vk,bkij->bvij', self.binding, R) # (B, Nb, 3, 3)
        tv = torch.einsum('vk,bki->bvi', self.binding, t) # (B, Nb, 3)

        # Pose the bound vertices and replace them in the LBS posed skeleton
        v_rest = skel_v_rest[:, self.bound_idx] # (B, Nb, 3)
        v_posed = torch.matmul(Rv, v_rest.unsqueeze(-1))[..., 0] + tv # (B, Nb, 3)

        skel_v_posed = skel_v_posed.clone()
        skel_v_posed[:, self.bound_idx] = v_posed
        return skel_v_posed
