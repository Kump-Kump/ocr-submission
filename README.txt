# ROCm Vision-Language Traffic & License Plate OCR

End-to-end Optical Character Recognition (OCR) solution built on AMD ROCm GPU infrastructure using `Qwen/Qwen2.5-VL-3B-Instruct` to transcribe text from traffic signs and vehicle license plates under challenging visual conditions.

## Features
- **ROCm GPU Acceleration:** Built on `rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0` using PyTorch and Hugging Face `transformers`.
- **Broad Format Support:** Accepts `PNG`, `JPEG`, and `TIFF` images across arbitrary resolutions and aspect ratios.
- **Domain Transcription Rules:**
  - Strips state banners and slogans from US license plates while preserving full registration characters (including province prefixes on Chinese plates).
  - Transcribes regulatory road signs, speed limit postings, advisory plaques, and multi-line work zone signs top-to-bottom as single-spaced strings.
  - Handles motion blur, low-light glare, sensor noise, and off-axis perspective skew.

## Project Structure
- `app.py` — CLI inference script accepting `--input-image <path>` and writing structured JSON (`text` and `confidence`) to `/app/output/<image_name>_output.json`.
- `requirements.txt` — Python dependencies (`transformers`, `accelerate`, `pillow`, etc.).

## CLI Usage
```bash
python3 /app/app.py --input-image /app/input/image_01.png
```
