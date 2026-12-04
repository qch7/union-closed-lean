# Prior work on the union-closed lower bound

Sources checked on 2026-12-04. The PDFs are not in the repository: several are third-party papers, and Liu's arXiv
preprint is under arXiv's non-exclusive distribution licence, which does not allow redistribution. Download them into
`literature/` (ignored by git) and compare against the SHA-256 hashes below. BibTeX keys refer to `paper/refs.bib`.

c* = 0.38288525996679… is the limit of the single-coordinate entropy method (Costa–Sadhu).

## Papers

| Work | BibTeX key | Result | Source | Licence |
|---|---|---|---|---|
| J. Liu (2023) | `Liu2023` | 0.382709, conditional on numerically verified hypotheses; unconditional ≈ 0.3823455 | [arXiv:2306.08824v1](https://arxiv.org/abs/2306.08824v1) | arXiv non-exclusive distribution |
| Y. Jiang (2026-09) | `Jiang2026` | 0.38288525, computer-assisted | [arXiv:2609.08291v1](https://arxiv.org/abs/2609.08291v1) | CC BY 4.0 |
| A. Moffat (2026-09) | `Moffat2026` | Ceilings of the single-letter method: ≤ 1 − h(1/√2)/√2 = 0.383099 (classes containing product laws); ≤ c* (i.i.d. protocol + component hiding); conditional 0.38284. Ceilings formalised in Lean | [GitHub](https://github.com/moffatstudio/union-closed-constant), [paper.pdf](https://github.com/moffatstudio/union-closed-constant/blob/master/paper/paper.pdf), commit `6387746` (2026-09-10) | paper CC BY 4.0, code MIT |
| S. Costa, A. Sadhu (2026-10) | `CostaSadhu2026` | 0.3828852549667978; method limit c* | [arXiv:2610.02295v1](https://arxiv.org/abs/2610.02295v1) | CC BY 4.0 |
| A. Sadhu, T. Ursin (2026-10-12) | `SadhuUrsin2026` | c* + 9.2·10⁻⁵ ≈ 0.382977, computer-assisted, not refereed | [doi:10.5281/zenodo.23322347](https://doi.org/10.5281/zenodo.23322347) | CC BY 4.0 |
| A. Canli (Quantavane, with AI agents) (2026-11) | `Quantavane2026` | c* + 73/200000 = c* + 3.65·10⁻⁴ = 0.38325025996679779…, not refereed, no Lean verification, two independent interval-arithmetic programs | [GitHub](https://github.com/arhancanli/quantavane-union-closed), commit `4a71514` (2026-11-22); [quantavane.com](https://quantavane.com) still shows 0.38317526 | — |

### Notes

- Sadhu–Ursin: the Zenodo record also has
  [`Sadhu_Ursin_union_closed_source_and_ancillary.zip`](https://zenodo.org/records/23322347/files/Sadhu_Ursin_union_closed_source_and_ancillary.zip)
  (LaTeX sources, C++/Python verification programs, replay scripts).
- Quantavane has no standalone paper. The full proof is
  [`r13/SELF_CONTAINED.md`](https://github.com/arhancanli/quantavane-union-closed/blob/HEAD/r13/SELF_CONTAINED.md) (v6);
  the newest step is in [`r16/ROUND16.md`](https://github.com/arhancanli/quantavane-union-closed/blob/HEAD/r16/ROUND16.md).
  Reproduce with `sh check.sh r16e365`. Progress: c*+2.9e-4 (11-19) → c*+3.0e-4 (11-20) → c*+3.6e-4 → c*+3.65e-4 (11-22).
- Also cited by Quantavane: A. Sadhu, *The exact ceiling of the product relaxation*,
  [doi:10.5281/zenodo.22225967](https://doi.org/10.5281/zenodo.22225967); R. B. Boppana,
  [arXiv:2301.09664](https://arxiv.org/abs/2301.09664); J. Gilmer, [arXiv:2211.09055](https://arxiv.org/abs/2211.09055).

## Local copies (`literature/`)

| File | Source | SHA-256 |
|---|---|---|
| `arXiv_2306.08824v1.pdf` | https://arxiv.org/pdf/2306.08824v1 | `e7463fcb0d3fdfefb411289282ab344a6fee718e4f4368c1dd3cc832d0e17d5b` |
| `arXiv_2609.08291v1.pdf` | https://arxiv.org/pdf/2609.08291v1 | `f558c7e1a189bc2fa0269b1cd1b0a3a0e07fc434cff0c09617065ad1b7bb9b63` |
| `arXiv_2610.02295v1.pdf` | https://arxiv.org/pdf/2610.02295v1 | `1b8af23345abd5d1a7112a6dd635b2af0b350d747801bfe2ec1843243a283c87` |
| `Sadhu_Ursin_union_closed_lower_bound.pdf` | https://zenodo.org/records/23322347/files/Sadhu_Ursin_union_closed_lower_bound.pdf | `7fb40cc396c709aecd9fb06366c0fdbfeab506d6cd18ae878fc7f817f950fc5c` |
| `Sadhu_Ursin_union_closed_supplement.pdf` | https://zenodo.org/records/23322347/files/Sadhu_Ursin_union_closed_supplement.pdf | `7dd073eb4927ab156774fab5b47eb60b9bee05d829df76f1b103c6c54b4e1128` |
| `Moffat_union-closed-constant_paper.pdf` | https://raw.githubusercontent.com/moffatstudio/union-closed-constant/6387746/paper/paper.pdf | `59af047937a094d5db602f1694574e0a2cf58b2424eac501d3932fae2034e834` |

Check with `sha256sum literature/*.pdf`.
