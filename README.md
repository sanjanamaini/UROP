# Finding pure regions in a hyperspectral image

Research code from an undergraduate research project (UROP). A hyperspectral image is a stack of hundreds of colour bands per pixel. The idea was to split one into a few abundance maps with a tensor decomposition, then search those maps for regions made of a single material, and cluster what was found.

## How it works

`step1.py` loads the image tensor and runs a rank-3 PARAFAC decomposition with tensorly, turning the factors into an abundance matrix. `normalise.py` scales it to 0 to 1.

`step2.py` is the part written from scratch: a recursive quadtree that keeps splitting the matrix into quarters until a square passes a purity test, meaning one value dominates its histogram. Each pure square becomes a node, stored as its centre of gravity and representative value.

`elbowmethod.py` and `step3.py` cluster those nodes with k-means (the elbow plot was used to pick k, and `step3.py` fixes it at 2). `showanything.py` draws the nodes as a Voronoi diagram.

The notebooks (`urop.ipynb`, `urop2.ipynb`, `trybs.ipynb`) are the working versions of the same pipeline with different purity thresholds, an iterative version of the quadtree, and t-SNE and association-rule experiments that were not finished.

## What it does not show

There is no ground truth here, so nothing measures whether the pure regions are really single materials. The source image (`030907-20x-roi4.npy`) is not in the repository, and the scripts expect it in a sibling `../Assets/` folder. This is exploratory code, kept as it was left.

## Run it

```
pip install numpy tensorly scikit-learn scipy matplotlib pandas mlxtend
# put the source tensor at ../Assets/030907-20x-roi4.npy, then run in order:
python step1.py && python normalise.py && python step2.py && python step3.py && python showanything.py
```
