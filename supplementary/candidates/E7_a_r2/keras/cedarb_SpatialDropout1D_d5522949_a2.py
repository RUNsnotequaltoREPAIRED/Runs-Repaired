import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d55229497f960151a60279ac566181af4f89ea60.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.SpatialDropout1D(**data)