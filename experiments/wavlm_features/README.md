# WavLM feature controls (Table 4)

This module implements the feature operations after WavLM extraction for the **Late**, **Late + late**, and **Late + early** controls. It works on tensors from a frozen teacher. Both augmented variants retain the complete 256-dimensional teacher projection and append a 64-dimensional branch.

Run the synthetic CPU checks from this directory with Python 3.11–3.13 and PyTorch 2.9.1.

```sh
python -m unittest discover -v
```

## Inputs for one fitted model

- `deep` has shape `[clips, 3, 256]`. Use the teacher's raw projection for each of three aligned crops.
- For **Late + late**, `duplicated_late(late)` repeats the first 512 coordinates of the time-averaged 768-dimensional transformer output. The cached 512-dimensional prefix also works.
- For **Late + early**, `early_statistics(conv)` concatenates time means and population standard deviations of the 512 convolutional channels before the transformer. Supply `[clips, 3, frames, 512]` activations.
- Each branch needs its own frozen training mean and positive scale, both length 1024, plus the fitted linear weight of shape `[64, 1024]` and bias of length 64. Use float32 inputs and parameters.

```python
from frozen_directsum import early_statistics, duplicated_late, project_extra, pool_crops

baseline = pool_crops(deep)
extra = early_statistics(conv)  # or duplicated_late(late) with its own parameters
branch = project_extra(extra, mean, scale, weight, bias)
embedding = pool_crops(deep, branch)
```

The projection applies GELU per crop. The export averages each raw block across crops in float64 and rounds each mean to float32 before conversion back to float64. The Late baseline returns that 256-dimensional mean. The two augmented variants separately unit-normalize both means, concatenate them and divide by √2. A near-zero block uses the first coordinate unit vector.

The tests use synthetic inputs. No model was trained and sample-level accuracy was not rerun. Reproducing Table 4 requires the original audio preprocessing, fitted teachers and branch parameters, train-only statistics and downstream evaluation. These files cover only feature construction and pooling.
