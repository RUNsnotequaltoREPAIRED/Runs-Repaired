import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))
for key in list(data.keys()):
    value = data[key]
    if isinstance(value, np.ndarray) and value.size == 1:
        data[key] = value.item()
tensorflow.keras.layers.SpatialDropout2D(**data)