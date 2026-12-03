# STEPWISE Handwritten Evaluation Dataset

This directory holds the 10-sample Class 10 evaluation set (`HW01`–`HW10`) covering 10 representative topics, including 8 attempts with a specific earliest error (`HW01`–`HW08`) and 2 completely correct attempts (`HW09`–`HW10`).

## Expected Image Files

Place real handwritten notebook photographs in `assets/test_data/images/` using these exact filenames:

- `HW01.png` — Quadratic factorisation (`x² - 5x + 6 = 0`)
- `HW02.png` — Arithmetic progression (`a = 3, d = 4`, 10th term)
- `HW03.png` — Coordinate geometry (distance between `A(2,3)` and `B(5,7)`)
- `HW04.png` — Trigonometry (`2 sin 30° + cos 60°`)
- `HW05.png` — Mensuration (cylinder volume, `r = 3 cm, h = 7 cm, pi = 22/7`)
- `HW06.png` — Statistics (weighted mean with frequencies `1, 3, 2`)
- `HW07.png` — Probability (3 red, 2 blue, `P(blue)`)
- `HW08.png` — Word problem / quadratic (`length = width + 2, area = 48`)
- `HW09.png` — Word problem / simultaneous equations (no error)
- `HW10.png` — Polynomials (`x² - 7x + 12`, zeroes & coefficients, no error)

## Recommended Image Capture Guidelines

- One problem per photograph.
- Include the original question and numbered working steps (`1.`, `2.`, ...).
- Use legible handwriting on plain or lined paper.
- Photograph the page straight-on with even lighting (avoid shadows and glare).
- Include all mathematical symbols (`²`, `√`, fractions, degrees, units).
- **Do not** generate fake handwriting or digital text screenshots as substitutes.

## Running Evaluation

```powershell
.venv\Scripts\python.exe scripts\evaluate_dataset.py --sample HW03
.venv\Scripts\python.exe scripts\evaluate_dataset.py --all
```

