# MBPP test fixture attribution

`mbpp-validation.jsonl` contains 20 records derived from the validation split of
**Mostly Basic Python Problems (MBPP)**:

- Dataset: https://huggingface.co/datasets/google-research-datasets/mbpp
- Original project: https://github.com/google-research/google-research/tree/master/mbpp
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Changes: reformatted into slime JSONL with `question`, `unit_tests`, and
  `reference_solution` fields by `prepare_mbpp_data.py`; no model outputs were
  added.

Please cite:

```bibtex
@article{austin2021program,
  title={Program Synthesis with Large Language Models},
  author={Austin, Jacob and Odena, Augustus and Nye, Maxwell and Bosma, Maarten
          and Michalewski, Henryk and Dohan, David and Jiang, Ellen and Cai,
          Carrie and Terry, Michael and Le, Quoc and others},
  journal={arXiv preprint arXiv:2108.07732},
  year={2021}
}
```

The CC BY 4.0 license text is available at
https://creativecommons.org/licenses/by/4.0/legalcode.
