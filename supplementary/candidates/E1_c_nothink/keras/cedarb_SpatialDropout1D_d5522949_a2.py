import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d55229497f960151a60279ac566181af4f89ea60.p', 'rb'))
# rate may be an array-like; ambiguous truth value — pass scalar rate only
if 'rate' in data and isinstance(data['rate'], (np.ndarray, list, tuple)):
    data.pop('rate')
tensorflow.keras.layers.SpatialDropout1D(**data)