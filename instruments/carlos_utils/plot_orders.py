#!/usr/bin/env python3
"""Visualiza los órdenes trazados por bachesAIpipe.py sobre MasterFlat.fits o P.fits."""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Superpone los trazos de trace.pkl sobre MasterFlat.fits o P.fits"
    )
    parser.add_argument(
        "red_dir",
        type=Path,
        help="Directorio de salida de la reducción (donde están trace.pkl, MasterFlat.fits y P.fits)",
    )
    parser.add_argument(
        "--image",
        choices=("MasterFlat.fits", "P.fits"),
        default="MasterFlat.fits",
        help="Imagen FITS de fondo (por defecto: MasterFlat.fits)",
    )
    parser.add_argument(
        "--aperture",
        type=int,
        default=None,
        help="Opcional: dibuja también las bandas ±apertura en píxeles",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Opcional: guarda la figura en disco (ej. orders.png o orders.pdf) en lugar de solo mostrarla",
    )
    parser.add_argument(
        "--cmap",
        default="gray",
        help="Mapa de colores para la imagen de fondo (por defecto: gray)",
    )
    return parser.parse_args()


def load_order_labels(red_dir: Path, n_orders: int) -> dict[int, int]:
    """Lee order_id.pkl si existe para mapear índice de fila -> orden físico."""
    order_id_path = red_dir / "order_id.pkl"
    if not order_id_path.exists():
        return {}
    with order_id_path.open("rb") as f:
        info = pickle.load(f, encoding="latin1")
    mapping = info.get("order_mapping")
    if mapping:
        return {int(row): int(phys) for row, phys in mapping if 0 <= row < n_orders}
    return {}


def main() -> None:
    args = parse_args()
    red_dir = args.red_dir.expanduser().resolve()
    trace_path = red_dir / "trace.pkl"
    img_path = red_dir / args.image

    if not trace_path.exists():
        raise FileNotFoundError(f"No se encontró {trace_path}")
    if not img_path.exists():
        raise FileNotFoundError(f"No se encontró {img_path}")

    with trace_path.open("rb") as f:
        trace = pickle.load(f, encoding="latin1")
    coeffs = np.asarray(trace["c"], dtype=float)
    n_orders = len(coeffs)

    data = fits.getdata(img_path).astype(float)

    # En bachesAIpipe.py:
    # - MasterFlat.fits tiene forma (n_dispersion, n_spatial), pero trace["c"]
    #   evalúa x sobre shape[0] y devuelve la coordenada en shape[1].
    # - P.fits se genera a partir de master_flat.T, por lo que ya tiene forma
    #   (n_spatial, n_dispersion).
    if args.image == "MasterFlat.fits":
        img_to_plot = data.T
    else:
        img_to_plot = data

    ny, nx = img_to_plot.shape
    x = np.arange(nx)
    labels = load_order_labels(red_dir, n_orders)

    vmin, vmax = ZScaleInterval().get_limits(np.nan_to_num(img_to_plot))

    fig, ax = plt.subplots(figsize=(14, 8), constrained_layout=True)
    ax.imshow(
        img_to_plot,
        origin="lower",
        cmap=args.cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
    )

    for i, c in enumerate(coeffs):
        y = np.polyval(c, x)
        color = "cyan" if i % 2 == 0 else "yellow"
        ax.plot(x, y, color=color, lw=0.9, alpha=0.9)

        if args.aperture is not None and args.aperture > 0:
            ax.plot(x, y - args.aperture, color=color, lw=0.5, ls="--", alpha=0.6)
            ax.plot(x, y + args.aperture, color=color, lw=0.5, ls="--", alpha=0.6)

        # Etiqueta cerca del centro (si cae dentro de la imagen)
        mid = nx // 2
        ym = y[mid]
        if 0 <= ym < ny:
            text = f"#{i} (m={labels[i]})" if i in labels else f"#{i}"
            ax.text(
                mid,
                ym + 2,
                text,
                color=color,
                fontsize=7,
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.45),
            )

    method = trace.get("trace_method", "standard_peaks_v1")
    degree = trace.get("trace_degree", "?")
    ax.set_title(
        f"{args.image} — {n_orders} órdenes trazados "
        f"(método: {method}, grado: {degree})"
    )
    ax.set_xlabel("Eje de dispersión (px)")
    ax.set_ylabel("Eje espacial (px)")
    ax.set_xlim(0, nx - 1)
    ax.set_ylim(0, ny - 1)

    if args.save:
        fig.savefig(args.save, dpi=200)
        print(f"Figura guardada en: {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()