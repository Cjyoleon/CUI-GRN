# CUI-GRN
CUI-GRN is a computational framework for gene regulatory network inference from single-cell RNA sequencing data.

## Installation

This project was tested on Linux with Python 3.9.23 and PyTorch 1.9.1 (CUDA 11.1), install the dependencies from the repository root:
```bash
python -m pip install -r requirements.txt --find-links https://download.pytorch.org/whl/torch_stable.html
```

## Usage

CUI-GRN requires single-cell RNA-seq expression data in the following format:

Input: `G × N` expression matrix (G genes × N cells)

**Command to run model**

```bash
python code/main.py --epochs 30 --batch_size 256 --net Non-Specific --num 1000 --data mHSC-GM
```

## Contact

For questions, contact: yuliyang_0@126.com
