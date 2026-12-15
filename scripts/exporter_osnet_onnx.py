r"""Exporte OSNet (poids boxmot / notre réentraînement) en ONNX, pour l'utiliser dans Docker avec onnxruntime,
comme le détecteur : même moteur pour les deux réseaux, temps comparables, et quantification int8 possible
(leviers frugaux). Entrée du modèle : lot de découpes (N, 3, 256, 128), RGB normalisé ImageNet ; sortie :
vecteurs (N, 512) NON normalisés (la normalisation est faite par src/apparence_onnx.py, comme boxmot).

À lancer avec l'environnement torch + boxmot (depuis le dossier du dépôt) :
    ..\venv-reid\Scripts\python -m pip install onnx onnxscript
    ..\venv-reid\Scripts\python scripts/exporter_osnet_onnx.py
Sortie : models/osnet_x1_0_soccertrack.onnx. Vérification ensuite dans Docker : scripts/verifier_osnet_onnx.py.
"""

import argparse
from pathlib import Path

import torch


def main():
    depot = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--poids", type=Path, default=depot.parent / "modeles_reid" / "osnet_x1_0_soccertrack.pt")
    parser.add_argument("--sortie", type=Path, default=None)
    args = parser.parse_args()
    sortie = args.sortie or depot / "models" / f"{args.poids.stem}.onnx"

    from boxmot.reid.backends.pytorch_backend import PyTorchBackend
    modele = PyTorchBackend(weights=args.poids, device=torch.device("cpu"), half=False).model.eval()
    exemple = torch.zeros(2, 3, 256, 128)
    options = dict(input_names=["decoupes"], output_names=["vecteurs"], opset_version=17,
                   dynamic_axes={"decoupes": {0: "n"}, "vecteurs": {0: "n"}})
    try:
        torch.onnx.export(modele, exemple, str(sortie), dynamo=False, **options)
    except TypeError:  # anciennes versions de torch sans l'argument dynamo
        torch.onnx.export(modele, exemple, str(sortie), **options)
    with torch.no_grad():
        ref = modele(torch.randn(3, 3, 256, 128))
    print(f"[OK] {sortie} ({sortie.stat().st_size / 1e6:.1f} Mo), sortie PyTorch de forme {tuple(ref.shape)}")


if __name__ == "__main__":
    main()
