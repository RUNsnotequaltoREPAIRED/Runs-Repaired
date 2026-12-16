import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))
if 'negative_slope' in data:
    try:
        slope = float(data['negative_slope'])
    except (TypeError, ValueError):
        slope = 0.01
    if not np.isfinite(slope) or slope < 0:
        slope = 0.01
    data['negative_slope'] = slope
tensorflow.keras.layers.LeakyReLU(**data)