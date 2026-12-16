import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))

rate = data.get('rate', 0.0)
if not isinstance(rate, (int, float, np.floating)) or rate < 0.0 or rate > 1.0:
    data['rate'] = 0.0

tensorflow.keras.layers.SpatialDropout3D(**data)