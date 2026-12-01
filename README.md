# dagset

Build dataset pipelines as a graph instead of a chain, so samples can branch and merge, branches can share their random draws, and a failing sample tells you where it failed.

## The problem

Most data pipelines are a linear chain of transforms: torchvision `Compose`, `tf.data` `map`. That is fine until one sample has to go through two different paths and come back together: an image and its mask that must get the same random rotation, or an input and a target computed from the same record by different steps. A chain cannot express the branching, cannot guarantee that two branches draw the same random numbers, and when a sample breaks halfway through you get an exception or a silent skip, not the place where it broke.

## Example

```python
import random
from dagset import Node, Zip

class ListSource(Node):
    def setup(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def forward(self, index): #index is injected
        return self.items[index]

class AddNoise(Node):
    def setup(self, sigma=0.1):
        self.sigma = sigma
    def forward(self, x, seed): #seed is injected
        rng = random.Random(seed)
        return x + rng.gauss(0.0, self.sigma)

source = ListSource(items=[1.0, 2.0, 3.0]) #config always by keyword
noisy = AddNoise(source, sigma=0.5) #parents always positional
pair = Zip([source, noisy])
pair[0] #(1.0, 1.38...), a new draw on every access while training
pair.eval()
pair[0] #from now on, the same value every time for this index
```

## What it does

- Each step is a `Node`: configuration goes in `setup()`, the work in `forward()`, parents are passed positionally (one, a list, or a dict).
- `forward()` receives the sample `index` and a `seed` if it asks for them. The seed mixes the index, a draw made once per access and the node's salt: in training mode every access gets a new draw (fresh augmentations each epoch), in eval mode the draw is fixed (same output for the same index), and nodes created with the same `salt` get the same seed, so two branches can apply the same random transform.
- `Zip`, `Merge` and `Select` combine and pick outputs; `ToTorch` and `ToNumPy` convert them.
- A sample that fails becomes a `_FailedSample` that keeps its origin (which node, which index). `ReplacerCollate` replaces it with another sample, `PopCollate` drops it.
- Any node can be indexed like a dataset and fed to a torch `DataLoader`, or iterated without torch with `node.iterate(num_workers=...)`, which spreads the work over processes.
- Outputs of a parent are copied before a child touches them. Tensors, arrays and builtins are copied fast; for your own types, register a copier: `register_copier(MyGraph, lambda g: g.clone())`.
- Single file, no required dependencies, Python 3.10 or newer. torch and numpy are optional.

## Install

```bash
pip install git+https://github.com/RaulSofia/dagset.git
```

## Status

Version 0.1. It works and runs the data loading of my research every day, but the API may still change, and there are no dedicated tests yet. The git history goes back to December 2025: it was extracted from the research repositories where the module grew, so older commit messages talk about those projects.

MIT license.
