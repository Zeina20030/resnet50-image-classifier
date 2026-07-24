"""Shared configuration: the 12-class subset and normalization constants."""

# 12 visually distinct breeds hand-picked from the Oxford-IIIT Pet dataset's
# 37 classes (25 dog breeds + 12 cat breeds). Chosen to span very different
# silhouettes, coat textures/colors and sizes so the classes are separable
# even after ImageNet-pretrained features are reused as-is.
TARGET_CLASSES = [
    "Sphynx",              # cat, hairless
    "Bengal",               # cat, spotted coat
    "Russian Blue",         # cat, short blue-grey coat
    "Persian",               # cat, long-haired, flat face
    "Chihuahua",             # dog, very small
    "Pug",                   # dog, small, flat-faced, wrinkly
    "Great Pyrenees",        # dog, large, white, fluffy
    "Beagle",                # dog, medium, tri-color hound
    "Shiba Inu",             # dog, medium, fox-like, orange
    "Saint Bernard",         # dog, very large, brown/white
    "Yorkshire Terrier",     # dog, small, long silky coat
    "Boxer",                 # dog, medium, short-haired, brindle/fawn
]

NUM_CLASSES = len(TARGET_CLASSES)

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SEED = 42
