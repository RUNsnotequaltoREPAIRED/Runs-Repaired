import pickle
import types
import numpy as np
import tensorflow

# Compatibility: Keras 3 dropped the experimental.preprocessing namespace, so re-expose TextVectorization there.
_tv = getattr(tensorflow.keras.l