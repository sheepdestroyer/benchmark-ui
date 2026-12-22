#!/usr/bin/env python3
"""Build deterministic, zero-PII benchmark fixtures for local LLM stack evaluation.

Produces:
  1. ``<output-dir>/ocr_gold/``: 6-page FR+JA legal OCR PNG gold suite
     (``gold.json`` + ``manifest.json``) compatible with ``bench_ocr.py``.
  2. ``<output-dir>/mrcr_tasks.json``: 3 multi-needle MRCR recall tasks
     (32K, 100K, 180K) with ``target.prefix`` and ``target.answer`` compatible
     with ``bench_mrcr.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_OUTPUT_DIR = Path("eval_fixtures")
DEFAULT_MRCR_SEED = 20261219
DEFAULT_MRCR_SPECS: tuple[tuple[str, int, int, int], ...] = (
    ("mrcr8-64k-0", 32000, 4, 2),
    ("mrcr8-128k-0", 100000, 6, 4),
    ("mrcr8-240k-0", 180000, 8, 5),
)

LATIN_FONTS = [
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
]
MONO_FONTS = [
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]
CJK_FONTS = [
    "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/google-noto-serif-cjk-vf-fonts/NotoSerifCJK-VF.ttc",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf",
]

OCR_CASES: tuple[tuple[str, str, list[str], dict[str, Any]], ...] = (
    (
        "ocr-01-typed-fr",
        "typed_fr",
        [
            "COUR D'APPEL DE VERSAILLES - CHAMBRE DE LA FAMILLE",
            "RG n° 26/04187 - Audience du 14 décembre 2026 à 09h30",
            "",
            "BORDEREAU DE COMMUNICATION DE PIÈCES",
            "Maître Claire DELACROIX-MOREL, avocat au barreau de Paris",
            "Pour : Monsieur Julien VASSEUR, né le 03/07/1984 à Lyon (69)",
            "Contre : Madame Élodie RENARD-LEFEBVRE, domiciliée à Antony (92160)",
            "",
            "Pièce n° 14 : Attestation scolaire du 18 novembre 2026 (2 pages)",
            "Pièce n° 15 : Relevé bancaire IBAN FR76 3000 4012 3400 0101 2345 678",
            "Montant total réclamé : 1 482,50 € par mois, indexé sur l'indice INSEE.",
        ],
        {"cjk": False, "mono": False, "degraded": False, "stamp": None},
    ),
    (
        "ocr-02-verbatim-typos",
        "verbatim_typos",
        [
            "PROCÈS-VERBAL DE CONSTAT D'HUISSIER",
            "Référence dossier : C-2026-8841-B / Minute n° 419",
            "",
            "M. Henri LEFEBVVRE déclare avoir apeller le secrétariat le 09/10/2026.",
            "L'acte mentionne « les brimelles trosqués » sans aucune rature.",
            "Le témoin indique que M. velmà brelonait près de l'entrée nord.",
            "Adresse inscrite : 17 bis rue des Chênes-Verts, 78000 Versailes.",
            "Code d'accès relevé sur l'avis : TR-9940-X^ » (vérifié sur place).",
        ],
        {"cjk": False, "mono": False, "degraded": False, "stamp": None},
    ),
    (
        "ocr-03-degraded-scan",
        "degraded",
        [
            "EXTRAIT D'ACTE DE NAISSANCE - COPIE INTÉGRALE",
            "Mairie du 15e arrondissement de Paris - Année 2019",
            "Acte n° 002941 / Enregistré le 22 mai 2019 à 14 heures 12",
            "",
            "Prénom(s) : Lucas, Kenji",
            "Nom de famille : VASSEUR",
            "Mention marginale : Reconnu conjointement par ses parents le 10/06/2019.",
            "Délivré conforme au registre le 02 décembre 2026.",
        ],
        {"cjk": False, "mono": False, "degraded": True, "stamp": None},
    ),
    (
        "ocr-04-stamp-finance",
        "stamp",
        [
            "FACTURE D'HONORAIRES N° FA-2026-0318",
            "Cabinet Lemaire & Associés - SIRET 812 459 301 00024",
            "",
            "Rédaction des conclusions récapitulatives n° 3 :   2 400,00 € HT",
            "Frais de timbre fiscal dématérialisé :                225,00 €",
            "TVA applicable (20,0 %) :                             480,00 €",
            "NET À PAYER SOUS 30 JOURS :                         3 105,00 € TTC",
            "",
            "Règlement effectué par virement SEPA le 11/12/2026.",
        ],
        {
            "cjk": False,
            "mono": True,
            "degraded": False,
            "stamp": "CERTIFIÉ CONFORME\n12/12/2026\nGREFFE",
        },
    ),
    (
        "ocr-05-bilingual-ja",
        "typed_ja",
        [
            "CERTIFICAT DE RÉSIDENCE / 住民票の写し",
            "Ville de Yokohama - Arrondissement de Naka (神奈川県横浜市中区)",
            "Date d'émission / 発行日 : 2026年11月28日 (28 novembre 2026)",
            "",
            "Nom / 氏名 : 佐藤 健太 (SATO Kenta)",
            "Numéro de dossier / 整理番号 : YK-2026-07741",
            "Statut : Résident permanent / 永住者",
            "Observation : Document certifié exact pour procédure civile en France.",
        ],
        {"cjk": True, "mono": False, "degraded": False, "stamp": None},
    ),
    (
        "ocr-06-table-schedule",
        "screenshot_photo",
        [
            "CALENDRIER D'HÉBERGEMENT - PÉRIODE SCOLAIRE 2026-2027",
            "Semaine | Du (vendredi 18h) | Au (dimanche 19h) | Parent",
            "--------|-------------------|-------------------|-------",
            "S45     | 06/11/2026        | 08/11/2026        | Père",
            "S47     | 20/11/2026        | 22/11/2026        | Père",
            "S49     | 04/12/2026        | 06/12/2026        | Père",
            "Noël 1  | 19/12/2026 10h00  | 26/12/2026 14h00  | Mère",
            "Noël 2  | 26/12/2026 14h00  | 03/01/2027 18h00  | Père",
        ],
        {"cjk": False, "mono": True, "degraded": False, "stamp": None},
    ),
)

FILLER_SENTENCES = (
    "Distributed storage nodes replicate immutable audit blocks across three independent availability zones every forty seconds.",
    "Network telemetry collectors aggregate latency histograms by ingress host and discard malformed packets before indexing.",
    "The regional compliance committee reviewed quarterly archive retention policies without modifying encryption key rotation intervals.",
    "Automated container builds verify cryptographic digests and emit structured provenance records to the artifact registry.",
    "Thermal sensors mounted along the rear chassis manifold reported nominal inlet temperatures during overnight soak cycles.",
    "Database read replicas synchronize WAL segments over loopback sockets with strict certificate validation enabled.",
)


def _find_font(
    candidates: list[str], size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the first available TrueType font from ``candidates`` or fall back to Pillow default."""
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_page(
    ocr_dir: Path,
    filename: str,
    lines: list[str],
    *,
    cjk: bool = False,
    mono: bool = False,
    degraded: bool = False,
    stamp: str | None = None,
) -> tuple[Path, str]:
    """Render one synthetic legal OCR page to PNG and return ``(path, sha256)``."""
    ocr_dir.mkdir(parents=True, exist_ok=True)
    width, height = 1240, 1754
    bg = (242, 239, 231) if degraded else (255, 255, 255)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = _find_font(
        CJK_FONTS if cjk else (MONO_FONTS if mono else LATIN_FONTS),
        28,
    )
    y = 90
    for line in lines:
        draw.text(
            (85, y),
            line,
            fill=(25, 25, 25) if degraded else (10, 10, 10),
            font=font,
        )
        y += 46
    if stamp:
        stamp_font = _find_font(LATIN_FONTS, 30)
        draw.rectangle([760, 130, 1170, 260], outline=(160, 25, 25), width=4)
        draw.text((780, 155), stamp, fill=(160, 25, 25), font=stamp_font)
    if degraded:
        img = img.rotate(-1.1, expand=False, fillcolor=bg)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
    out_path = (ocr_dir / filename).resolve()
    img.save(out_path, format="PNG")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return out_path, sha


def build_ocr_gold(ocr_dir: Path | str) -> dict[str, Any]:
    """Build the 6-page FR+JA legal OCR gold suite compatible with ``bench_ocr.py``."""
    out_dir = Path(ocr_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agreed: list[dict[str, Any]] = []
    manifest_pages: list[dict[str, Any]] = []

    for pid, stratum, lines, kw in OCR_CASES:
        png_path, sha = render_page(out_dir, f"{pid}.png", lines, **kw)
        text = "\n".join(line for line in lines if line)
        if kw["stamp"]:
            text = f"{text}\n{kw['stamp']}"
        agreed.append(
            {
                "page_id": pid,
                "stratum": stratum,
                "png_path": str(png_path),
                "png_sha256": sha,
                "text": text,
            }
        )
        manifest_pages.append(
            {
                "page_id": pid,
                "stratum": stratum,
                "png_path": str(png_path),
                "png_sha256": sha,
            }
        )

    (out_dir / "gold.json").write_text(
        json.dumps({"agreed": agreed}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"pages": manifest_pages}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"ocr_dir": str(out_dir.resolve()), "pages": len(agreed)}


def build_mrcr_tasks(
    out_path: Path | str,
    *,
    specs: tuple[tuple[str, int, int, int], ...] = DEFAULT_MRCR_SPECS,
    seed: int = DEFAULT_MRCR_SEED,
) -> dict[str, Any]:
    """Build deterministic multi-needle MRCR tasks compatible with ``bench_mrcr.py``."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    for task_id, approx_tokens, n_needles, target_idx in specs:
        target_chars = approx_tokens * 4
        prefix = f"RND-{rng.randint(1000, 9999)}-"
        needles = [
            (
                f"ENTRY #{i + 1}: The verified audit passphrase for project-omega "
                f"release {i + 1} is: {prefix}ALPHA-{100 + i * 17}-SIGMA-{900 - i * 13}."
            )
            for i in range(n_needles)
        ]
        target_answer = (
            f"{prefix}ALPHA-{100 + target_idx * 17}-SIGMA-{900 - target_idx * 13}"
        )
        chunk_chars = target_chars // (n_needles + 1)
        messages: list[dict[str, str]] = []
        for idx in range(n_needles + 1):
            buf: list[str] = []
            cur = 0
            while cur < chunk_chars:
                sentence = rng.choice(FILLER_SENTENCES)
                buf.append(sentence)
                cur += len(sentence) + 1
            text = " ".join(buf)
            if idx < n_needles:
                text = f"{text}\n\n{needles[idx]}\n\n"
            messages.append(
                {"role": "user", "content": f"Log segment {idx + 1}:\n{text}"}
            )
            messages.append(
                {"role": "assistant", "content": f"Acknowledged log segment {idx + 1}."}
            )
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Return ONLY the exact verified audit passphrase from ENTRY #{target_idx + 1} "
                    f"(starting with prefix '{prefix}'), with no extra commentary."
                ),
            }
        )
        tasks.append(
            {
                "id": task_id,
                "kind": "mrcr",
                "target": {"prefix": prefix, "answer": target_answer},
                "messages": messages,
                "max_tokens": 256,
            }
        )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(tasks), encoding="utf-8")
    return {
        "mrcr_path": str(dest.resolve()),
        "tasks": len(tasks),
        "size_bytes": dest.stat().st_size,
    }


def build_all_fixtures(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    mrcr_specs: tuple[tuple[str, int, int, int], ...] = DEFAULT_MRCR_SPECS,
) -> dict[str, Any]:
    """Generate both the OCR gold suite and MRCR task fixtures under ``output_dir``."""
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    ocr_info = build_ocr_gold(base / "ocr_gold")
    mrcr_info = build_mrcr_tasks(base / "mrcr_tasks.json", specs=mrcr_specs)
    return {**ocr_info, **mrcr_info}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for fixture generation."""
    parser = argparse.ArgumentParser(
        description="Build deterministic zero-PII OCR gold and MRCR evaluation fixtures."
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory for generated fixtures (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    info = build_all_fixtures(args.output_dir)
    print(f"Wrote {info['pages']} OCR gold pages to {info['ocr_dir']}")
    print(
        f"Wrote {info['tasks']} MRCR tasks "
        f"({info['size_bytes'] / 1e6:.2f} MB) to {info['mrcr_path']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
