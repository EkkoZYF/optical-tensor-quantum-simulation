import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import gc
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from Rayleigh_Sommerfeld_Diffraction import get_the_max

ALL1_result = []
W = [1, 2, 4, 8, 8, 4, 2]
L = [2, 4, 8, 8, 4, 2, 1]
Wave = [0.510e-6, 0.520e-6, 0.530e-6, 0.540e-6, 0.550e-6, 0.560e-6, 0.570e-6,0.580e-6]

def readoutresults(DA_POTMM_A, round, round2, site):
    grid_size_full = DA_POTMM_A.shape[0]
    grid_size_full2 = DA_POTMM_A.shape[1]
    out = 5
    sep = int(3000 / out)
    z = 300e-3
    px = 3.6e-6
    wg = Wave[1] - Wave[0]

    start = 1 * grid_size_full2 / 2 + ((2 * Wave[0] - Wave[1] + Wave[0]) / 2 * z / (px ** 2) / 5)
    end = 1 * grid_size_full2 / 2 + (
                (2 * Wave[7] + Wave[7] - Wave[6]) / 2 * z / (px ** 2) * (1 / 5 + 5.1 * 0.75 * 3 / 80 + 0.7 / 10))
    DA_POTMM_A = DA_POTMM_A[int(grid_size_full / 2 - out * sep / 2 - sep / 6): int(
        grid_size_full / 2 + (out - 1) * sep / 2 - sep / 2 * 1.2),
    int(start): int(end)]
    # DA_int_A = DA_temp_A ** 2

    ## Read Result
    mid = L[3] / 2 + 1
    part = torch.zeros([W[site], 4, L[site]])
    for j in range(L[site]):
        if j < mid:
            start1 = grid_size_full2 / 2 + (
                        (2 * Wave[0] - wg) / 2 * z / (px ** 2) * (1 / 5 + j * 0.75 * 3 / 10 / L[site])) - start
            end1 = grid_size_full2 / 2 + (
                        (2 * Wave[W[site] - 1] + wg) / 2 * z / (px ** 2) * (1 / 5 + j * 0.75 * 3 / 10 / L[site])) - start
        else:
            start1 = grid_size_full2 / 2 + ((2 * Wave[0] - wg) / 2 * z / (px ** 2) * (
                        1 / 5 + 5.1 * 0.75 * 3 / 80 + (j - mid) * 0.35 * 3 / 10 / (L[site] - mid))) - start
            end1 = grid_size_full2 / 2 + ((2 * Wave[W[site] - 1] + wg) / 2 * z / (px ** 2) * (
                        1 / 5 + 5.1 * 0.75 * 3 / 80 + (j - mid) * 0.35 * 3 / 10 / (L[site] - mid))) - start
        part[:, :, j] = get_the_max(torch.from_numpy(DA_POTMM_A[:, int(start1):int(end1)]), 4, W[site]).transpose(-1, -2)

    return part

def getresults(MPS_POTMM, MPS_POTMM_All1, ref):
    MPS_POTMM = [a / b for a, b in zip(MPS_POTMM, MPS_POTMM_All1)]
    MPS_POTMM = [torch.stack([t[:, 0, :] - t[:, 2, :],t[:, 1, :] - t[:, 3, :]], dim=1) for t in MPS_POTMM]
    # MPS_POTMM = [torch.copysign(torch.abs(a), b) for a, b in zip(MPS_POTMM, ref)]
    # for a, b in zip(MPS_POTMM, ref):
    #     mask = b.abs() <= 0.2 * a.abs()
    #     a[mask] = b[mask]
    maxvalue = max(t.max() for t in MPS_POTMM)
    MPS_POTMM = [x / maxvalue for x in MPS_POTMM]
    return MPS_POTMM
    # torch.save(MPS_final,'MPS_final.pt')
