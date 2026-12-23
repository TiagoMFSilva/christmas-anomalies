#%%
from pathlib import Path
from PIL import Image

imgs = [Image.open(p).convert("RGB") for p in sorted(Path("figures/").glob("*.png"))]
imgs[0].save("climate_mistletoe_postcards.pdf", save_all=True, append_images=imgs[1:])
# %%
