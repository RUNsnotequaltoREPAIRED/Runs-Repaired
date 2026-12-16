import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))
for key in ('alpha', 'negative_slope'):
    if key in data and data[key] is not None:
        val = float(data[key])
        if not np.isfinite(val) or val < 0:
            val = 0.01
        data[key] = val
tensorflow.keras.layers.LeakyReLU(**data)