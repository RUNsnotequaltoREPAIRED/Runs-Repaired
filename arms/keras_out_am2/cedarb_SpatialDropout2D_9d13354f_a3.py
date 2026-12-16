import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/9d13354f6f576d0de606bb48886cf4e0ef74fb67.p', 'rb'))
rate_val = np.ravel(data['rate'])[0]
data['rate'] = float(np.clip(rate_val, 0.0, 1.0))
tensorflow.keras.layers.SpatialDropout2D(**data)