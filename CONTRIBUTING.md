# Contributing Notes

This repository is organized as a small scientific Python package. Keep reusable logic in `src/tcl_safe_adapt/`, script entry points in `scripts/`, and generated outputs outside version control.

Before opening a pull request, run:

```bash
pytest
ruff check .
```
