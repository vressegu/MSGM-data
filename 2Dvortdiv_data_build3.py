#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import matplotlib.pyplot as plt
from PIL import Image
import os
import shutil

import re
import numpy as np
from pathlib import Path

def plots(X, Y, U, V):
    # X, Y may be non-uniform → use pcolormesh (respects coordinates)
    # fig, axs = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    fig, axs = plt.subplots(1,2, figsize=(12, 5), constrained_layout=True)

    Umax = 10

    # # X as a field
    # pcm = axs[0,0].pcolormesh(X, Y, X, shading='auto')
    # axs[0,0].set_title("X grid (mm)")
    # axs[0,0].set_aspect('equal')
    # fig.colorbar(pcm, ax=axs[0,0])

    # # Y as a field
    # pcm = axs[0,1].pcolormesh(X, Y, Y, shading='auto')
    # axs[0,1].set_title("Y grid (mm)")
    # axs[0,1].set_aspect('equal')
    # fig.colorbar(pcm, ax=axs[0,1])

    # U component
    pcm = axs[0].pcolormesh(X, Y, U, shading='auto', vmin=-Umax,vmax=Umax)
    axs[0].set_title("U (m/s)")
    axs[0].set_aspect('equal')
    axs[0].set_xlabel("x [mm]")
    axs[0].set_ylabel("y [mm]")
    fig.colorbar(pcm, ax=axs[0])
    # axs[0].set_ylim([-Umax, Umax])

    # V component
    pcm = axs[1].pcolormesh(X, Y, V, shading='auto', vmin=-Umax,vmax=Umax)
    axs[1].set_title("V (m/s)")
    axs[1].set_aspect('equal')
    axs[1].set_xlabel("x [mm]")
    axs[1].set_ylabel("y [mm]")
    fig.colorbar(pcm, ax=axs[1])
    # axs[1].set_ylim([-Umax, Umax])

    plt.show()

    # Quiver (thinned)
    plt.figure(figsize=(6,6))
    step = max(1, int(min(X.shape) / 60))  # auto-thin
    plt.quiver(X[::step, ::step], Y[::step, ::step],
               U[::step, ::step], V[::step, ::step], scale=50)
    plt.gca().set_aspect('equal')
    plt.title("Velocity field (quiver)")
    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    plt.show()
    # plt.savefig('PIV_quiver.png', dpi=300   )



def plots_vort(X, Y, U):
    # X, Y may be non-uniform → use pcolormesh (respects coordinates)
    fig, axs = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)

    Umax = 5
    # U component
    pcm = axs.pcolormesh(X, Y, U, shading='auto', vmin=-Umax,vmax=Umax)
    axs.set_title("vorticity (1/s)")
    axs.set_aspect('equal')
    axs.set_xlabel("x [mm]")
    axs.set_ylabel("y [mm]")
    fig.colorbar(pcm, ax=axs)

    plt.show()


def plots_div(X, Y, U):
    # X, Y may be non-uniform → use pcolormesh (respects coordinates)
    fig, axs = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)

    Umax = 4
    # U component
    pcm = axs.pcolormesh(X, Y, U, shading='auto', vmin=-Umax,vmax=Umax)
    axs.set_title("divergence (1/s)")
    axs.set_aspect('equal')
    axs.set_xlabel("x [mm]")
    axs.set_ylabel("y [mm]")
    fig.colorbar(pcm, ax=axs)

    plt.show()



def compute_div_vort(X, Y, U, V, coords_in_mm=True, eps=1e-12):
    """
    Centered finite differences on the interior (crop by 1).
    Handles non-uniform rectilinear grids from PIV/DaVis.

    Args:
        X, Y, U, V : 2D arrays of shape (ny, nx)
        coords_in_mm : if True, converts X,Y from mm to meters before differencing
        eps : small tolerance to avoid division by ~0 in degenerate cells

    Returns:
        Xc, Yc : interior coordinates, shape (ny-2, nx-2)
        div    : ∂u/∂x + ∂v/∂y, shape (ny-2, nx-2)  [1/s if coords in meters]
        vort   : ∂v/∂x − ∂u/∂y, shape (ny-2, nx-2)  [1/s if coords in meters]
    """
    # Optionally convert coordinates to meters so units are SI
    if coords_in_mm:
        X = X / mmm
        Y = Y / mmm

    # Interior coords (cell centers for centered scheme)
    Xc = X[1:-1, 1:-1]
    Yc = Y[1:-1, 1:-1]

    # Local spacings (non-uniform aware)
    dY = Y[1:-1, 2:] - Y[1:-1, :-2]    # Δy across columns at interior rows
    dX = X[2:, 1:-1] - X[:-2, 1:-1]    # Δx down rows at interior cols

    # Guard against zero/near-zero spacing (duplicate coords etc.)
    dX = np.where(np.abs(dX) < eps, np.sign(dX) * eps + (dX == 0)*eps, dX)
    dY = np.where(np.abs(dY) < eps, np.sign(dY) * eps + (dY == 0)*eps, dY)

    # Centered differences on the interior
    dudy = (U[1:-1, 2:] - U[1:-1, :-2]) / dY
    dvdx = (V[2:, 1:-1] - V[:-2, 1:-1]) / dX

    dvdy = (V[1:-1, 2:] - V[1:-1, :-2]) / dY
    dudx = (U[2:, 1:-1] - U[:-2, 1:-1]) / dX

    # Divergence and 2D scalar vorticity (ωz)
    div  = dudx + dvdy
    vort = dvdx - dudy

    return Xc, Yc, div, vort


_HEADER_NXNY_RE = re.compile(r"\b4\s+(\d+)\s+(\d+)\b")

def _parse_header_for_nx_ny(header_line: str):
    """
    Extract nx, ny from a DaVis header line like:
    '#DaVis 10.x 2C vector field 4 545 740 "x [mm]";"y [mm]";"Vx [m/s]";"Vy [m/s]"'
    or '#DaVis 10.0.5 2D-vector 4 578 660 ...'
    """
    m = _HEADER_NXNY_RE.search(header_line)
    if not m:
        return None, None
    nx, ny = int(m.group(1)), int(m.group(2))
    return nx, ny

def load_piv_txt(path):
    """
    Robust loader for DaVis 2C vector field exports.
    Supports:
      - header starting with '#DaVis', with '... 4 nx ny ...'
      - semicolon or tab separators
      - dot or comma decimals
    Returns:
      x, y, u, v (1D), data(N,4), nx, ny (may be None if not found)
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError(f"Empty file: {path}")

    header = lines[0].strip()
    nx_h, ny_h = _parse_header_for_nx_ny(header)

    data_rows = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue

        # Normalize decimal comma to dot (safe even if no commas)
        s = s.replace(",", ".")

        # Normalize separators to space
        s = s.replace("\t", " ")
        s = s.replace(";", " ")

        parts = s.split()
        # Expect at least 4 columns: x y u v
        if len(parts) < 4:
            # skip malformed/short lines robustly
            continue

        try:
            x = float(parts[0])
            y = float(parts[1])
            u = float(parts[2])
            v = float(parts[3])
        except ValueError:
            continue

        data_rows.append((x, y, u, v))

    if not data_rows:
        raise ValueError(f"No data rows parsed from: {path}")

    data = np.array(data_rows, dtype=float)
    x, y, u, v = data[:, 0], data[:, 1], data[:, 2], data[:, 3]

    # return x, y, u, v, data, nx_h, ny_h
    return x, y, u, v, nx_h, ny_h


boolplot = True

# folder = Path(" [write your path here] /newPIV2")
folder = Path(" [write your path here] /largerImage")
folderData = Path("/Volumes/T7/2025-07-30-export-reynolds3900-7500-images") # more data

if not os.path.exists(folder):
           os.mkdir(folder)

prefix = "Serie_"

# nx_f = 4
nx_f = 64
d = nx_f**2
data = np.empty((2*d, 0))   # if not already

for file in sorted(folderData.glob(prefix + "*.txt")):
    file_name = os.path.join(folderData, file)
    print("Processing", file_name)

    x, y, u, v, nx_h, ny_h = load_piv_txt(file_name)

    nx = 740
    ny = 545
    X = x.reshape(nx, ny,order='F')
    Y = y.reshape(nx, ny,order='F')
    U = u.reshape(nx, ny,order='F')
    V = v.reshape(nx, ny,order='F')

    if boolplot:
        plots(X, Y, U, V)

    # Convert coords to meters (if X,Y are in mm)
    mmm = 1.0
    Xm = X / mmm
    Ym = Y / mmm
    Xc, Yc, div, vort = compute_div_vort(Xm, Ym, U, V)  # now div & vort are in 1/s

    # Visualize
    if boolplot:
        # plot_scalar_field(Xc, Yc, div,  "Divergence", "∂u/∂x + ∂v/∂y [1/s]")
        # plot_scalar_field(Xc, Yc, vort, "Vorticity",  "∂v/∂x − ∂u/∂y [1/s]")
        plots_vort(Xc, Yc, vort)
        plots_div(Xc, Yc, div)

    rows = (Xc[:, 0] >= -20/ mmm) & (Xc[:, 0] <= 20/ mmm)
    cols = (Yc[ 0,:] >= -15/ mmm) & (Yc[0,:] <= 25/ mmm)
    # rows = (Xc[:, 0] >= -30/ mmm) & (Xc[:, 0] <= 10/ mmm)
    # cols = (Yc[ 0,:] >= -5/ mmm) & (Yc[0,:] <= 10/ mmm)
    Xc, Yc, vortc, divc = Xc[rows][:, cols], Yc[rows][:, cols], vort[rows][:, cols], div[rows][:, cols]
    
    if boolplot:
        plots_vort(Xc, Yc, vortc)
        plots_div(Xc, Yc, divc)

    ix = np.linspace(0,Xc.shape[0]-1,nx_f,dtype=int)
    iy = np.linspace(0,Xc.shape[1]-1,nx_f,dtype=int)
    # ix = range(100,120,5)
    # iy = range(10,30,5)
    if boolplot:
        print("ix:", list(ix))
        print("iy:", list(iy))

    Xcc = Xc[np.ix_(ix, iy)]
    Ycc = Yc[np.ix_(ix, iy)]
    vortcc = vortc[np.ix_(ix, iy)]
    divcc = divc[np.ix_(ix, iy)]
    print("Thinned points:", Xcc.shape)
    if boolplot:
        plots_vort(Xcc, Ycc, vortcc)
        plots_div(Xcc, Ycc, divcc)

    Xcc = Xcc.flatten()
    Ycc = Ycc.flatten()
    vortcc = vortcc.flatten()
    divcc = divcc.flatten()
    dataPt = np.concat((vortcc[:, np.newaxis],divcc[:, np.newaxis]),axis=0)
    dataPt = dataPt.flatten()

    data = np.concatenate((data, dataPt.reshape(-1, 1)), axis=1)

    # do your processing…
    np.save(folder / f"{file.stem}_vortdiv.npy", dataPt)

file_name_tot = os.path.join(folder, "vortdivtot.npy")
np.save(file_name_tot , data)