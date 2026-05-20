from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

# Load images
img1 = mpimg.imread("data/immgen/tracks_immgen_12-107880350-107980000.png")
img2 = mpimg.imread("data/immgen/tracks_immgen_18-88880000-88950000.png")

# Create figure with 2 rows
fig, axes = plt.subplots(2, 1, figsize=(8, 10), constrained_layout=True)

# Top image
axes[0].imshow(img1)
axes[0].axis("off")
axes[0].set_title("T specific peak")
# Bottom image
axes[1].imshow(img2)
axes[1].axis("off")
axes[1].set_title("preT specific peak")

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_5.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_5.pdf", dpi=300)
