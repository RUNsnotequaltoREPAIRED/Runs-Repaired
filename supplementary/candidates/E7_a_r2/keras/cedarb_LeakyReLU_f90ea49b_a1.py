import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))
if 'negative_slope' in data and data['negative_slope'] is not None:
    try:
        slope = float(data['negative_slope'])
        data['negative_slope'] = abs(slope) if slope < 0 else slope
    except (TypeError, ValueError, OverflowError):
        data['negative_slope'] = 0.3
else:
    data['negative_slope'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)