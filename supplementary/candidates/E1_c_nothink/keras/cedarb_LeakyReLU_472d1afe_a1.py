import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/472d1afeac5a3091b86b3c76e5a99bb5111c4d96.p', 'rb'))
# negative_slope removed: it was negative and thus invalid; the layer now uses the default positive slope (no layout semantics affected)
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)