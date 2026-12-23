"""Change-detection datasets: Hi-UCD mini and LEVIR-CD.
 
HiUCD_Dataset
  everything=True  -> (im1, im2, changemap, landcover1, landcover2)
  everything=False -> (im1, landcover1)                                (default)
LEVIRCD_Dataset    -> (im1, im2, changemap)
 
Augmentation (same default for both): augment=None -> on for 'train', off for 'val'/'test'.
Random flips H/V + rotation 0/90/180/270, applied identically to every image and label map.
 
Randomness (crops + augmentation) uses the torch RNG only, so a single
torch.manual_seed(0) right before iterating a loader reproduces exactly the same samples.
Both classes are built the same way:
  __init__    : list the files, decide random crop vs tile grid, optionally preload
  _open(idx)  : open the T1, T2 and label PNG of image idx (PIL, full size)
  transform   : cut the same window (crop_window) in the three, convert to tensors (+ domain shift on T2, Hi-UCD)
  __getitem__ : sample number -> (image, tile), transform, decode the labels, augment, return
Only the label decoding differs, because the label files differ:
  Hi-UCD = one PNG with 3 channels (land cover T1, land cover T2, change 0 / 1 / 2)
  LEVIR  = one single-channel PNG, black 0 = no change / white 255 = change (binarised at > 127)
Change map returned by both: long (crop, crop) in {0, 1}.

"""
import os
 
import torch
from torch.utils.data import Dataset
from PIL import Image #opens NG files 
from torchvision.transforms import v2 # colour adjustment (domain shift) 
import torchvision.transforms.functional as TF #crop, to_tensor, pil_to_tensor, etc.
 
# Override with: export BCD_DATA_FOLDER=/path   /   export LEVIR_ROOT=/path
HiUCD_ROOT = os.getenv("BCD_DATA_FOLDER", "/data/gaetane") # default Hi-UCD root (env variable, else this path); scripts pass cfg["root"]
LEVIR_ROOT = os.getenv("LEVIR_ROOT", "/data/gaetane/LEVIR-CD") 
 
# Allowed split names. Used by: HiUCD_Dataset.__init__ and LEVIRCD_Dataset.__init__ (reject a wrong `type`),
# scripts/sanity_checks.py main (loops over the three splits).
SPLITS = ("train", "val", "test") #only allowed value of type
 
 
# ---------------------------------------------------------------- shared helpers
 
def list_png(folder):
    if not os.path.isdir(folder): #if folder missing -> Clear error now
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(".png")) #PNG names sorted alphabetically 
 
 
def check_pairs(names1, names2, names_cd, where):
    """T1 / T2 / label folders must hold exactly the same file names, otherwise the
    i-th files of the three sorted lists are not the same tile and pairs get mixed up."""
    if not (names1 == names2 == names_cd): #the three lists of names must be idetical 
        diff = (set(names1) ^ set(names2)) | (set(names1) ^ set(names_cd)) #names present in one folder but not in the others 
        raise ValueError(f"T1 / T2 / label file names do not match in {where}, e.g. {sorted(diff)[:5]}") 
    if not names1:
        raise ValueError(f"No .png file found in {where}")
 
 
def paired_augment(*tensors):
    """Same random flips / 90° rotation for all tensors (images (3,H,W) and maps (H,W))."""
    if torch.rand(1).item() < 0.5:
        tensors = [t.flip(-1) for t in tensors]
    if torch.rand(1).item() < 0.5:
        tensors = [t.flip(-2) for t in tensors]
    k = int(torch.randint(0, 4, (1,)))
    if k:
        tensors = [torch.rot90(t, k, dims=(-2, -1)) for t in tensors]
    return tuple(tensors)

def crop_window(img_h, img_w, cs, tiles_x, tile=None):
    """Top-left corner (i, j) of the cs x cs window to cut.
    tile=None: random position, drawn on the torch RNG exactly like torchvision's RandomCrop.get_params
               (row then column; no draw when the crop is the whole image).
    tile=k   : tile k of the fixed grid, row-major (tiles_x tiles per row): k -> (row, col) = divmod(k, tiles_x).
    Used by HiUCD_Dataset.transform and LEVIRCD_Dataset.transform."""
    if tile is None:
        if img_h == cs and img_w == cs:          # crop = whole image (e.g. SAM, crop 1024): nothing to draw
            return 0, 0
        i = int(torch.randint(0, img_h - cs + 1, (1,)))   # random top row, 0 .. img_h - cs
        j = int(torch.randint(0, img_w - cs + 1, (1,)))   # random left column, 0 .. img_w - cs
        return i, j
    r, c = divmod(tile, tiles_x)                 # tile number -> (row, column) in the grid
    return r * cs, c * cs

def make_domain_shift(mode, brightness, contrast, saturation, hue):
    """Colour change applied to T2 only (simulates another sensor / season between the two dates).
    mode 'fixed': the same brightness, contrast, saturation and hue change on every T2 (systematic gap between
    the dates, learnable from T1; the raw copy cannot absorb it). Returns a function on a float (3, H, W) image
    in [0, 1], or None for mode 'none'."""
    if mode == "none":
        return None
    if mode == "fixed":
        def shift(img):
            img = v2.functional.adjust_brightness(img, 1 + brightness)   # factor 1.1 = 10 % brighter
            img = v2.functional.adjust_contrast(img, 1 + contrast)       # 1.2 = 20 % more contrast
            img = v2.functional.adjust_saturation(img, 1 + saturation)   # 1.1 = colours 10 % more saturated
            return v2.functional.adjust_hue(img, hue)                    # hue offset, in [-0.5, 0.5]
        return shift
    raise ValueError(f"Unknown domain_shift {mode!r} (none | fixed)") 
# ---------------------------------------------------------------- Hi-UCD mini
 
HIUCD_FOLDERS = {
    "train": ("HiUCD_mini/train/image/2017/9", "HiUCD_mini/train/image/2018/9", "HiUCD_mini/train/mask_merge/2017_2018/9"),
    "val":   ("HiUCD_mini/val/image/2017/9",   "HiUCD_mini/val/image/2018/9",   "HiUCD_mini/val/mask_merge/2017_2018/9"),
    # NOTE: test is a different time pair (2018 -> 2019) than train / val (2017 -> 2018)
    "test":  ("HiUCD_mini/test/image/2018/9",  "HiUCD_mini/test/image/2019/9",  "HiUCD_mini/test/mask_merge/2018_2019/9"),
}
 
 
class HiUCD_Dataset(Dataset):
    """Change detection + land cover dataset for Hi-UCD mini (1024x1024 RGB, 0.1 m/px, Tallinn).

    Layout: root/HiUCD_mini/{split}/image/{year}/9/*.png and .../mask_merge/{year1}_{year2}/9/*.png
    (train / val: 2017 -> 2018, test: 2018 -> 2019). Label PNG channels: land cover T1, land cover T2
    (0 = unlabelled, 1..9 = classes), change (0 = unlabelled, 1 = no change, 2 = change).

    Returns (everything=True, used by build_dataset): (image1, image2, changemap, landcover1, landcover2)
      image1, image2         : float (3, cropsize, cropsize) in [0, 1]
      changemap              : int (cropsize, cropsize) in {0, 1}   (unlabelled counted as no change)
      landcover1, landcover2 : long (cropsize, cropsize) in 0..9

    Cropping (cropsize = cfg["crop"], 256):
      - train      : one random crop per image per epoch
      - val / test : one random crop per image, or with eval_tiles=True a fixed grid of non-overlapping
                     tiles covering the whole image (1024 / 256 -> 16 per image)
    """
    # cropsize modifié à 224 pour que ce soit un multiple de 14 pour l'encoder DINOv2
    def __init__(self, cropsize=224, type="train", root=HiUCD_ROOT, augment=None,
                                  everything=False, preload=False, eval_tiles=False, domain_shift=None,
                                  max_images=None):
        if type not in SPLITS:
            raise ValueError(f"type must be one of {SPLITS}, got {type!r}")
 
        f1, f2, fcd = (os.path.join(root, f) for f in HIUCD_FOLDERS[type]) #full path of the T1, T2, label folders 
        names1, names2, names_cd = list_png(f1), list_png(f2), list_png(fcd) # sorted PNG names in each folder 
        check_pairs(names1, names2, names_cd, os.path.dirname(f1)) #same name every where else error 
        names = names1[:max_images] if max_images else names1   # max_images: quick runs (smoke test)
 
        self.im1 = [os.path.join(f1, n) for n in names] #full path of the T1 images 
        self.im2 = [os.path.join(f2, n) for n in names] #T2 images with the same name as T1 
        self.lab = [os.path.join(fcd, n) for n in names] #label with the same name as T1 and T2 
 
        self.type = type # remember the split type
        self.cropsize = cropsize 
        self.everything = everything # what __getitem__ returns (see module docstring
        self.augment = (type == "train") if augment is None else augment
        self.domain_shift = domain_shift   # None, or a function applied to T2 (see make_domain_shift)
        # eval_tiles=True: val / test = fixed grid of non-overlapping tiles covering the whole image (every pixel
        # scored, like LEVIR test). Train always keeps one random crop per image.
        with Image.open(self.im1[0]) as im:      # all images assumed the same size
            self.img_w, self.img_h = im.size # image width and height (1024 x 1024)
        if cropsize > min(self.img_w, self.img_h): # a crop cannot be bigger than the image (default 224) 
            raise ValueError(f"cropsize={cropsize} larger than image size {self.img_w}x{self.img_h}")
        self.tiles_y, self.tiles_x = self.img_h // cropsize, self.img_w // cropsize  # pixels past the last tile dropped
        self.random_crop = (type == "train") or (not eval_tiles)# True: one random crop per image; False: tile grid
        self.tiles_per_image = 1 if self.random_crop else self.tiles_y * self.tiles_x # samples per image (1, or 4 x 4 = 16)
        # preload=True: decode every PNG once and keep it in RAM 
        self.cache = [self._open(i) for i in range(len(self.im1))] if preload else None

    def _open(self, idx):
        image1 = Image.open(self.im1[idx]).convert("RGB")  # no-op if already RGB
        image2 = Image.open(self.im2[idx]).convert("RGB")
        masks = Image.open(self.lab[idx])
        masks.load() # decode now (PIL is lazy), so the file can be closed
        return image1, image2, masks

 
    def transform(self, im1, im2, lab, tile=None):
        cs = self.cropsize
        # tile None: random window (train, and val / test unless eval_tiles); tile k: fixed tile k of the grid
        i, j = crop_window(self.img_h, self.img_w, cs, self.tiles_x, tile)
        im1 = TF.to_tensor(TF.crop(im1, i, j, cs, cs))
        im2 = TF.to_tensor(TF.crop(im2, i, j, cs, cs))
        lab = TF.to_tensor(TF.crop(lab, i, j, cs, cs))  # mask NOT converted: keeps class ids (3 channels, id / 255)
        if self.domain_shift is not None:
            im2 = self.domain_shift(im2)              # T2 only, on every split
        return im1, im2, lab
 
    def __len__(self):
        return len(self.im1) * self.tiles_per_image # number of samples = images x crops per image
 
    def __getitem__(self, idx):
        idx, tile = (idx, None) if self.random_crop else divmod(idx, self.tiles_per_image) # one random crop per image (train) 
        #sample number = image number, no fixed tile tile grid (val / test with eval_tiles) split the sample number into (image, tile)
        image1, image2, masks = self.cache[idx] if self.cache is not None else self._open(idx) # from RAM if preloaded, else from disk
        image1, image2, masks = self.transform(image1, image2, masks, tile) # crop (+ domain shift on T2)
 
        # *255 recovers the uint8 ids exactly (checked: float32 round-trip is exact for 0..255)
        landcover1 = (masks[0] * 255).long()
        landcover2 = (masks[1] * 255).long()
        changemap = ((masks[2] * 255) == 2).long()  # binary: 1 = change (0 unlabelled and 1 no change -> 0)
 
        if self.augment:
            image1, image2, changemap, landcover1, landcover2 = paired_augment(
                image1, image2, changemap, landcover1, landcover2)
 
        if self.everything:
            out = (image1, image2, changemap, landcover1, landcover2)
        else:
            out = (image1, landcover1)
        return out
 
 
# ---------------------------------------------------------------- LEVIR-CD
 
class LEVIRCD_Dataset(Dataset):
    """Binary change detection dataset for LEVIR-CD (1024x1024 RGB, 0.5 m/px).
 
    Layout: root/{train,val,test}/{A,B,label}/*.png   (445 / 64 / 128 pairs)
    A = t1, B = t2, label: 0 = no change, 255 = building change.
    LEVIR = one single-channel PNG, black 0 = no change / white 255 = change; turned into 0 / 1 (> 127) in transform
 
    Returns (image1, image2, changemap)
      image1, image2 : float (3, cropsize, cropsize) in [0, 1]
      changemap      : long (cropsize, cropsize) in {0, 1}
 
    Cropping:
      - train : one random crop per image per epoch
      - val   : one random crop per image, like Hi-UCD (reproducible when wrapped in fixed_rng);
                val_tiles=True -> deterministic grid of non-overlapping tiles (1024 / 256 -> 16 per image)
      - test  : deterministic grid of tiles
    """
 
    EXCLUDE = {"train_76.png"}  # label unreadable on the workstation disk
 
    def __init__(self, cropsize=256, type="train", root=LEVIR_ROOT, augment=None,
                                  val_tiles=False, preload=False, max_images=None):
        if type not in SPLITS:
            raise ValueError(f"type must be one of {SPLITS}, got {type!r}")
 
        split_root = os.path.join(root, type)
        self.folder_i1 = os.path.join(split_root, "A")
        self.folder_i2 = os.path.join(split_root, "B")
        self.folder_cd = os.path.join(split_root, "label")
 
        names1 = list_png(self.folder_i1)
        check_pairs(names1, list_png(self.folder_i2), list_png(self.folder_cd), split_root)
        names = [n for n in names1 if n not in self.EXCLUDE]
        self.names = names[:max_images] if max_images else names   # max_images: quick runs (smoke test)
 
        self.type = type
        self.cropsize = cropsize
        self.augment = (type == "train") if augment is None else augment # default: augment only on train
 
        with Image.open(os.path.join(self.folder_i1, self.names[0])) as im:  # all images assumed same size
            self.img_w, self.img_h = im.size
        if cropsize > min(self.img_w, self.img_h):
            raise ValueError(f"cropsize={cropsize} larger than image size {self.img_w}x{self.img_h}")
 
        self.tiles_y = self.img_h // cropsize  # pixels beyond the last full tile are dropped
        self.tiles_x = self.img_w // cropsize
        # one random crop per image (train, and val unless val_tiles) or a fixed grid of tiles (test)
        self.random_crop = type == "train" or (type == "val" and not val_tiles)
        self.tiles_per_image = 1 if self.random_crop else self.tiles_y * self.tiles_x
        # preload=True: decode every PNG once and keep it in RAM (same samples, only faster)
        self.cache = [self._open(i) for i in range(len(self.names))] if preload else None
 
    def __len__(self):
        return len(self.names) * self.tiles_per_image
 
    def _open(self, idx):
        name = self.names[idx]
        im1 = Image.open(os.path.join(self.folder_i1, name)).convert("RGB")
        im2 = Image.open(os.path.join(self.folder_i2, name)).convert("RGB")
        lab = Image.open(os.path.join(self.folder_cd, name)).convert("L")  # robust if label saved as RGB
        return im1, im2, lab
 
    def transform(self, im1, im2, lab, tile=None):
        cs = self.cropsize
        # tile None: random window (train, and val unless val_tiles); tile k: fixed tile k of the grid (test)
        i, j = crop_window(self.img_h, self.img_w, cs, self.tiles_x, tile)
        im1 = TF.to_tensor(TF.crop(im1, i, j, cs, cs))
        im2 = TF.to_tensor(TF.crop(im2, i, j, cs, cs))
        lab = TF.pil_to_tensor(TF.crop(lab, i, j, cs, cs))[0]   # raw uint8 (cs, cs), 0 / 255
        return im1, im2, lab

    def __getitem__(self, idx):
        idx, tile = (idx, None) if self.random_crop else divmod(idx, self.tiles_per_image)   # sample -> (image, tile)
        image1, image2, lab = self.cache[idx] if self.cache is not None else self._open(idx)  # from RAM if preloaded, else from disk
        image1, image2, lab = self.transform(image1, image2, lab, tile)                       # crop

        changemap = (lab > 127).long()   # binary: 255 -> 1 = change, 0 -> 0 (odd values > 127 count as change)

        if self.augment:
            image1, image2, changemap = paired_augment(image1, image2, changemap)
        return image1, image2, changemap
 
# ---------------------------------------------------------------- entry point for scripts
 
def build_dataset(cfg, split, augment=None):
    """Used by train.py / evaluate.py: every parameter comes from the config (and is logged to W&B).

    augment=None -> cfg["augment"] on train, never on val / test.
    Pass augment=False to get the train set without augmentation (used to pick the threshold).
    """
    if augment is None:
        augment = cfg["augment"] if split == "train" else False
    if cfg["dataset"] == "hiucd":
        return HiUCD_Dataset(cropsize=cfg["crop"], type=split, root=cfg["root"],
                             augment=augment, everything=True, preload=cfg.get("preload", False),
                             eval_tiles=cfg.get("eval_tiles", False),
                             domain_shift=make_domain_shift(cfg.get("domain_shift", "none"), cfg.get("shift_brightness", 0.1),
                                                            cfg.get("shift_contrast", 0.2), cfg.get("shift_saturation", 0.0),
                                                            cfg.get("shift_hue", 0.02)),
                             max_images=cfg.get("max_images"))
    if cfg["dataset"] == "levir":
        return LEVIRCD_Dataset(cropsize=cfg["crop"], type=split, root=cfg["root"], augment=augment,
                               val_tiles=cfg.get("val_tiles", False), preload=cfg.get("preload", False),
                               max_images=cfg.get("max_images"))  
    raise ValueError(f"Unknown dataset {cfg['dataset']!r}")
